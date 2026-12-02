"""Coupled sub-basin water balance + canopy tipping simulator (blueprint section 3A).

Per sub-basin b and year t (monthly water balance inside each year):

    phi_bt = phi0 + phi1 * sum_k w_k A_{b,t-k} - phi2 * max(0, A_bt - tau)^2          (root/litter buffering)
    kc_bt  = min(kc_max, kc_base + kc_tree * A_bt + kc_excess * max(0, A_bt - tau))    (transpiration demand)
    E      = min(kc_bt * PET, W + infiltration) * f(W),  f(W) = min(1, W / (0.5 Smax))
    quick  = qf * P * (1 - gamma_buf * phi)                                           (peak attenuation)
    recharge = overflow(W > Smax) + perc_rate * (1 + 2 phi) * W                       (infiltration benefit)
    baseflow = kb * G

Local runoff (quick + baseflow) is routed instantaneously down the HydroBASINS tree with the
upstream-inclusive drainage matrix U.  Annual outputs at each sub-basin outlet:
    q_peak_mm = max monthly outlet flow;  q_low_mm = min 3-month running mean (dry-season low flow).

Deviation from the blueprint: E is capped at kc_max*PET (not PET) so deep-rooted trees above
tau can transpire more than the reference crop, which is what creates the baseflow penalty.
Below tau, phi raises infiltration/recharge -> an *intermediate* optimum tree cover for
low flows (cf. the infiltration-trade-off hypothesis, Ilstedt et al. 2016 Sci. Rep.).

All state arrays are (R, n): R parallel parameter/scenario runs x n sub-basins.
"""
from __future__ import annotations

import numpy as np

PARAM_KEYS = ["tau", "kc_base", "kc_tree", "kc_excess", "kc_max", "phi0", "phi1", "phi2",
              "gamma_buf", "quickflow_frac", "perc_rate", "baseflow_k",
              "maturation_mid", "maturation_slope"]


def params_from_config(cfg: dict, tau: float | None = None) -> dict:
    p = {k: float(cfg[f"sim_{k}"]) for k in PARAM_KEYS if k != "tau"}
    p["tau"] = float(cfg["tipping_canopy_share_default"] if tau is None else tau)
    return p


def maturation_weights(K: int, mid: float, slope: float) -> np.ndarray:
    k = np.arange(K + 1)
    w = 1.0 / (1.0 + np.exp(-(k - mid) / slope))
    return w / w.sum()


def simulate(P, PET, A_year, smax, area, U, p: dict, K: int, A_pre=None, keep=("q_low_mm", "q_peak_mm", "aet_mm")):
    """Run the simulator.

    P, PET : (12*Y, n) monthly mm.  A_year : (Y, n) or (R, Y, n) canopy share in [0, 1].
    p      : dict of parameters; scalars or arrays of shape (R, 1) / (R, n).
    A_pre  : optional (K, n) or (R, K, n) cover for the K years before the period (default: first year).
    Returns dict of (R, Y, n) arrays.
    """
    A = np.asarray(A_year, float)
    if A.ndim == 2:
        A = A[None]
    Y, n = A.shape[1], A.shape[2]
    if P.shape != (12 * Y, n):
        raise ValueError(f"P has shape {P.shape}, expected {(12 * Y, n)}")
    arr = {k: np.asarray(v, float) for k, v in p.items()}
    R = max([A.shape[0]] + [v.shape[0] for v in arr.values() if v.ndim == 2])
    A = np.broadcast_to(A, (R, Y, n))
    if A_pre is None:
        pre = np.repeat(A[:, :1], K, axis=1)
    else:
        pre = np.broadcast_to(np.asarray(A_pre, float), (R, K, n))
    Apad = np.concatenate([pre, A], axis=1)
    mat_mid = max(0.5, float(arr["maturation_mid"]) + float(arr.get("species_maturation_shift", 0.0)))
    w = maturation_weights(K, mat_mid, float(arr["maturation_slope"]))
    Aeff = sum(w[k] * Apad[:, K - k:K - k + Y] for k in range(K + 1))

    tau, phi0, phi1, phi2 = arr["tau"], arr["phi0"], arr["phi1"], arr["phi2"]
    kcb, kct, kce, kcm = arr["kc_base"], arr["kc_tree"], arr["kc_excess"], arr["kc_max"]
    gbuf, qf, pr, kb = arr["gamma_buf"], arr["quickflow_frac"], arr["perc_rate"], arr["baseflow_k"]

    smax = np.asarray(smax, float)
    area = np.asarray(area, float)
    up_area = U @ area
    UT = U.T
    W = np.broadcast_to(0.5 * smax, (R, n)).copy()
    G = np.full((R, n), 40.0)
    out = {k: np.empty((R, Y, n)) for k in keep}
    # Species-specific transpiration adjustment:
    # High-transpiration species (e.g., Eucalyptus / exotic monocultures) have lower tipping threshold tau
    # and higher excess crop factor kc_excess compared to native broadleaf agroforestry.
    euc_share = arr.get("species_eucalyptus_share", 0.0)
    eff_tau = tau * (1.0 - 0.25 * euc_share)
    eff_kce = kce * (1.0 + 0.35 * euc_share)

    for y in range(Y):
        a = A[:, y]
        exc = np.maximum(0.0, a - eff_tau)
        phi = np.clip(phi0 + phi1 * Aeff[:, y] - phi2 * exc ** 2, 0.0, 0.95)
        kc = np.minimum(kcb + kct * a + eff_kce * exc, kcm)
        monthly = np.empty((12, R, n))
        aet = np.zeros((R, n))
        for m in range(12):
            t = 12 * y + m
            pm, em = P[t], PET[t]
            quick = qf * pm * (1.0 - gbuf * phi)
            infil = pm - quick
            fW = np.minimum(1.0, W / (0.5 * smax))
            e = np.minimum(kc * em * fW, W + infil)
            W = W + infil - e
            over = np.maximum(0.0, W - smax)
            W = W - over
            perc = pr * (1.0 + 2.0 * phi) * W
            W = W - perc
            G = G + over + perc
            base = kb * G
            G = G - base
            monthly[m] = ((quick + base) * area) @ UT / up_area
            aet += e
        if "q_low_mm" in out:
            roll = (monthly[:-2] + monthly[1:-1] + monthly[2:]) / 3.0
            out["q_low_mm"][:, y] = roll.min(axis=0)
        if "q_peak_mm" in out:
            out["q_peak_mm"][:, y] = monthly.max(axis=0)
        if "aet_mm" in out:
            out["aet_mm"][:, y] = aet
        if "phi" in out:
            out["phi"][:, y] = phi
    return out
