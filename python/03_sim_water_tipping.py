"""Stage 03 - calibrate and run the coupled water-canopy tipping simulator.

1. Optional Stage 1a (when calib_fit_water_balance: true): fit physical water-balance
   parameters (kc_base, kc_tree, kc_excess, quickflow_frac, perc_rate, baseflow_k, tau, gamma_buf)
   to gauged low & peak flows via Powell optimization.
2. Grid-calibrate (tau, gamma_buf) against gauged low/peak flows (log-SSE, profile likelihood).
3. Monte-Carlo parameter draws from the calibration posterior (+/-10% on kc_excess, phi2)
   -> simulation_draws.csv (uncertainty for R) and subbasin_uncertainty.csv.
4. MAP simulation for every sub-basin-year -> subbasin_year_panel.csv (Handoff A) and
   calibration_metrics.json (KGE, NSE, R2, log-RMSE).
5. Marginal scenario effects of adding canopy increments in each sub-basin, routed through the
   network, on exposure-weighted peak and low flows -> scenario_effects.csv (portfolio inputs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import common as C
import hydro_model as hm


def load_arrays(cfg, net, frc):
    ids = list(net["subbasin_id"])
    years = np.arange(cfg["first_year"], cfg["last_year"] + 1)
    clim = pd.read_csv(C.RAW / "climate_monthly.csv", dtype={"subbasin_id": str})
    clim = clim[clim.year.between(years[0], years[-1])].sort_values(["year", "month"])
    P = clim.pivot_table(index=["year", "month"], columns="subbasin_id", values="precip_mm")[ids].to_numpy()
    PET = clim.pivot_table(index=["year", "month"], columns="subbasin_id", values="pet_mm")[ids].to_numpy()
    A = frc.pivot(index="year", columns="subbasin_id", values="agro_cover_share")[ids].to_numpy()
    U = C.upstream_matrix(ids, list(net["downstream_id"]))
    return ids, years, P, PET, A, U, net["soil_smax_mm"].to_numpy(), net["area_km2"].to_numpy()


def hydro_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """Compute KGE, NSE, Pearson R2, and log-RMSE on valid paired arrays."""
    ok = np.isfinite(obs) & np.isfinite(sim) & (obs > 0) & (sim > 0)
    o, s = obs[ok], sim[ok]
    if len(o) < 5:
        return {"kge": np.nan, "nse": np.nan, "r2": np.nan, "log_rmse": np.nan}
    r = float(np.corrcoef(o, s)[0, 1])
    alpha = float(np.std(s) / max(np.std(o), 1e-9))
    beta = float(np.mean(s) / max(np.mean(o), 1e-9))
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    denom = float(np.sum((o - np.mean(o)) ** 2))
    nse = 1.0 - float(np.sum((o - s) ** 2)) / max(denom, 1e-9)
    log_rmse = float(np.sqrt(np.mean((np.log(s) - np.log(o)) ** 2)))
    return {"kge": kge, "nse": nse, "r2": r ** 2, "log_rmse": log_rmse}


def fit_water_balance(P, PET, A, smax, area, U, base, K, obs_lo, obs_pk, mask):
    """Optimize physical water-balance + tipping parameters via Powell on log-SSE."""
    keys = ["kc_base", "kc_tree", "kc_excess", "quickflow_frac", "perc_rate", "baseflow_k", "tau", "gamma_buf"]
    bounds = [
        (0.25, 0.90),   # kc_base
        (0.02, 0.50),   # kc_tree
        (0.20, 2.20),   # kc_excess
        (0.10, 0.75),   # quickflow_frac
        (0.005, 0.15),  # perc_rate
        (0.02, 0.35),   # baseflow_k
        (0.20, 0.85),   # tau
        (0.20, 0.90),   # gamma_buf
    ]
    x0 = np.array([np.clip(base[k], lo + 1e-3, hi - 1e-3) for k, (lo, hi) in zip(keys, bounds)], float)
    log_obs_lo = np.log(obs_lo[mask])
    log_obs_pk = np.log(obs_pk[mask])

    def loss(x):
        for v, (lo, hi) in zip(x, bounds):
            if v < lo or v > hi:
                return 1e12 + 1e6 * sum(max(0.0, lo - vv) + max(0.0, vv - hi) for vv, (lo, hi) in zip(x, bounds))
        cand = dict(base)
        for k, v in zip(keys, x):
            cand[k] = float(v)
        cand["kc_max"] = max(float(base["kc_max"]), cand["kc_base"] + cand["kc_tree"] + 0.3 * cand["kc_excess"])
        sim = hm.simulate(P, PET, A, smax, area, U, cand, K, keep=("q_low_mm", "q_peak_mm"))
        lo = np.log(np.maximum(sim["q_low_mm"][0][mask], 1e-3))
        pk = np.log(np.maximum(sim["q_peak_mm"][0][mask], 1e-3))
        return float(np.sum((lo - log_obs_lo) ** 2) + np.sum((pk - log_obs_pk) ** 2))

    res = minimize(loss, x0, method="Powell", options={"maxiter": 400, "xtol": 1e-3, "ftol": 1e-3})
    fitted = dict(base)
    for k, v, (lo, hi) in zip(keys, res.x, bounds):
        fitted[k] = float(np.clip(v, lo, hi))
    fitted["kc_max"] = max(float(base["kc_max"]), fitted["kc_base"] + fitted["kc_tree"] + 0.3 * fitted["kc_excess"])
    print(f"  water-balance fit: log-SSE={res.fun:.2f}, kc_base={fitted['kc_base']:.3f}, "
          f"qf={fitted['quickflow_frac']:.3f}, kb={fitted['baseflow_k']:.3f}, "
          f"tau_init={fitted['tau']:.3f}")
    return fitted


def main():
    cfg = C.cli_config("Calibrate and run water-canopy simulator")
    rng = np.random.default_rng(cfg["random_seed"] + 3)
    K = cfg["max_lag_years"]
    net = C.read_contract("network", cfg)
    frc = pd.read_csv(C.INTERIM / "forcing_subbasin_year.csv", dtype={"subbasin_id": str, "downstream_id": str,
                                                                    "region_id": str, "run_id": str})
    ids, years, P, PET, A, U, smax, area = load_arrays(cfg, net, frc)
    n, Y = len(ids), len(years)
    base = hm.params_from_config(cfg)

    obs_lo = frc.pivot(index="year", columns="subbasin_id", values="q_low_obs_mm")[ids].to_numpy()
    obs_pk = frc.pivot(index="year", columns="subbasin_id", values="q_peak_obs_mm")[ids].to_numpy()
    mask = ~np.isnan(obs_lo) & ~np.isnan(obs_pk) & (obs_lo > 0) & (obs_pk > 0)
    if mask.sum() < 30:
        raise ValueError("fewer than 30 gauged sub-basin-years; cannot calibrate tau")

    # ---------------- 0. optional physical water-balance calibration (real basins)
    if cfg.get("calib_fit_water_balance", False):
        base = fit_water_balance(P, PET, A, smax, area, U, base, K, obs_lo, obs_pk, mask)

    # ---------------- 1. calibration grid over (tau, gamma_buf)
    taus = np.round(np.arange(cfg["calib_tau_grid_min"], cfg["calib_tau_grid_max"] + 1e-9,
                              cfg["calib_tau_grid_step"]), 4)
    gams = np.array(cfg["calib_gamma_grid"], float)
    TT, GG = np.meshgrid(taus, gams, indexing="ij")
    p = dict(base, tau=TT.reshape(-1, 1), gamma_buf=GG.reshape(-1, 1))
    sim = hm.simulate(P, PET, A, smax, area, U, p, K, keep=("q_low_mm", "q_peak_mm"))
    lo = np.log(np.maximum(sim["q_low_mm"], 1e-3))[:, mask]
    pk = np.log(np.maximum(sim["q_peak_mm"], 1e-3))[:, mask]
    sse = ((lo - np.log(obs_lo[mask])) ** 2).sum(1) + ((pk - np.log(obs_pk[mask])) ** 2).sum(1)
    nobs = 2 * mask.sum()
    ll = -0.5 * nobs * np.log(sse / nobs)
    wts = np.exp(ll - ll.max())
    wts /= wts.sum()
    best = int(np.argmin(sse))
    tau_hat, gam_hat = float(TT.ravel()[best]), float(GG.ravel()[best])
    C.write_contract(pd.DataFrame({"run_id": cfg["run_id"], "tau": TT.ravel(), "gamma_buf": GG.ravel(),
                                   "sse_log": sse, "posterior_weight": wts}), "calibration_profile", cfg)
    print(f"  calibrated tau = {tau_hat:.3f}, gamma_buf = {gam_hat:.2f} (prior tau = {cfg['tipping_canopy_share_default']})")

    # ---------------- 2. Monte-Carlo uncertainty draws
    D = int(cfg["mc_draws"])
    pick = rng.choice(len(wts), size=D, p=wts)
    step_t = cfg["calib_tau_grid_step"]
    step_g = np.diff(gams).min() if len(gams) > 1 else 0.05
    d_tau = np.clip(TT.ravel()[pick] + rng.uniform(-step_t / 2, step_t / 2, D), 0.01, 0.99)
    d_gam = np.clip(GG.ravel()[pick] + rng.uniform(-step_g / 2, step_g / 2, D), 0.0, 1.0)
    d_kce = base["kc_excess"] * rng.uniform(0.9, 1.1, D)
    d_phi2 = base["phi2"] * rng.uniform(0.9, 1.1, D)
    pd_ = dict(base, tau=d_tau[:, None], gamma_buf=d_gam[:, None], kc_excess=d_kce[:, None], phi2=d_phi2[:, None])
    mc = hm.simulate(P, PET, A, smax, area, U, pd_, K, keep=("q_low_mm", "q_peak_mm"))
    last5_lo = mc["q_low_mm"][:, -5:].mean(1)   # (D, n)
    last5_pk = mc["q_peak_mm"][:, -5:].mean(1)
    C.write_contract(pd.DataFrame({
        "run_id": cfg["run_id"], "draw_id": np.arange(1, D + 1), "tau": d_tau, "gamma_buf": d_gam,
        "kc_excess": d_kce, "phi2": d_phi2,
        "basin_q_low_mm": (last5_lo * area).sum(1) / area.sum(),
        "basin_q_peak_mm": (last5_pk * area).sum(1) / area.sum()}), "simulation_draws", cfg)
    q = lambda a, s: np.percentile(a, s, axis=0)
    pd.DataFrame({"subbasin_id": ids,
                  "q_low_p05": q(last5_lo, 5), "q_low_p50": q(last5_lo, 50), "q_low_p95": q(last5_lo, 95),
                  "q_peak_p05": q(last5_pk, 5), "q_peak_p50": q(last5_pk, 50), "q_peak_p95": q(last5_pk, 95)}
                 ).to_csv(C.INTERIM / "subbasin_uncertainty.csv", index=False, float_format="%.6g")

    # ---------------- 3. MAP simulation -> Handoff A panel & goodness-of-fit metrics
    p_map = dict(base, tau=tau_hat, gamma_buf=gam_hat)
    m = hm.simulate(P, PET, A, smax, area, U, p_map, K, keep=("q_low_mm", "q_peak_mm", "aet_mm"))
    m_lo = hydro_metrics(obs_lo[mask], m["q_low_mm"][0][mask])
    m_pk = hydro_metrics(obs_pk[mask], m["q_peak_mm"][0][mask])
    metrics_payload = {
        "run_id": cfg["run_id"],
        "data_mode": cfg.get("data_mode", "synthetic"),
        "n_subbasins": int(n),
        "n_gauged_subbasins": int(mask.any(axis=0).sum()),
        "n_gauge_years": int(mask.sum()),
        "tau_map": tau_hat,
        "gamma_buf_map": gam_hat,
        "params": {k: float(v) for k, v in p_map.items()},
        "q_low": m_lo,
        "q_peak": m_pk,
    }
    (C.INTERIM / "calibration_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"  calibration fit: q_low KGE={m_lo['kge']:.3f} NSE={m_lo['nse']:.3f} R2={m_lo['r2']:.3f} | "
          f"q_peak KGE={m_pk['kge']:.3f} NSE={m_pk['nse']:.3f} R2={m_pk['r2']:.3f}")

    simdf = pd.DataFrame({"year": np.repeat(years, n), "subbasin_id": np.tile(ids, Y),
                          "q_low_mm": m["q_low_mm"][0].ravel(), "q_peak_mm": m["q_peak_mm"][0].ravel(),
                          "aet_mm": m["aet_mm"][0].ravel()})
    panel = frc.merge(simdf, on=["subbasin_id", "year"], validate="1:1")
    panel["tipping_flag"] = (panel["agro_cover_share"] > tau_hat).astype(int)
    panel["adopt_year"] = panel["adopt_year"].astype("Int64")
    C.write_contract(panel, "subbasin_year_panel", cfg)

    # ---------------- 4. marginal scenario effects (steady-state, mature canopy, recent climate)
    incs = np.array(cfg["portfolio_increments"], float)
    Ys = int(cfg["scenario_years"])
    spin = 2
    Pw, PETw = P[-12 * (Ys + spin):], PET[-12 * (Ys + spin):]
    a0 = A[-1]
    runs = [a0]
    meta = []
    for j in range(n):
        for d in incs:
            a = a0.copy()
            a[j] = min(0.95, a[j] + d)
            runs.append(a)
            meta.append((ids[j], d, a0[j], a[j]))
    Ar = np.repeat(np.array(runs)[:, None, :], Ys + spin, axis=1)

    sc = hm.simulate(Pw, PETw, Ar, smax, area, U, p_map, K, A_pre=np.repeat(np.array(runs)[:, None, :], K, axis=1),
                     keep=("q_low_mm", "q_peak_mm"))
    lo = sc["q_low_mm"][:, spin:].mean(1)   # (R, n)
    pk = sc["q_peak_mm"][:, spin:].mean(1)
    exp_lo, exp_pk = lo @ area, pk @ area   # exposure-weighted (mm*km2) across all outlets
    j_idx = np.repeat(np.arange(n), len(incs))
    r = np.arange(1, len(runs))
    slope = net["mean_slope_deg"].to_numpy()
    cost = np.array([d for _, d, _, _ in meta]) * area[j_idx] * 100 * cfg["portfolio_cost_usd_per_ha"] \
        * (1 + 0.02 * slope[j_idx]) / 1e6
    eff = pd.DataFrame(meta, columns=["subbasin_id", "delta", "cover_before", "cover_after"])
    eff = eff.assign(
        run_id=cfg["run_id"], cost_musd=cost,
        d_q_peak_exposure_pct=100 * (exp_pk[r] - exp_pk[0]) / exp_pk[0],
        d_q_low_exposure_pct=100 * (exp_lo[r] - exp_lo[0]) / exp_lo[0],
        d_q_peak_local_pct=100 * (pk[r, j_idx] - pk[0, j_idx]) / pk[0, j_idx],
        d_q_low_local_pct=100 * (lo[r, j_idx] - lo[0, j_idx]) / lo[0, j_idx],
        cropland_ha=area[j_idx] * 100 * (1 - eff["cover_before"].to_numpy()) * 0.6)
    eff["delta"] = np.repeat([incs], n, 0).ravel()   # nominal increment (key), realised shown in cover_after
    eff = eff.drop_duplicates(["subbasin_id", "delta"])
    C.write_contract(eff, "scenario_effects", cfg)

    # ---------------- 5. species-regime & co-benefit scenario table (native / mixed / exotic)
    clay = net["clay_pct"].to_numpy()
    soc_init = net["soc_gkg"].to_numpy()
    regimes = [
        ("native", 0.00, 1.00, 1.00, 1.00, 0.0),
        ("mixed",  0.35, 0.90, 0.78, 0.65, -0.4),
        ("exotic", 1.00, 0.75, 0.45, 0.25, -1.0),
    ]
    reg_frames = []
    for r_name, euc_sh, cost_mult, soc_mult, w_bio, mat_shift in regimes:
        p_reg = dict(p_map, species_eucalyptus_share=euc_sh, species_maturation_shift=mat_shift)
        sc_r = hm.simulate(Pw, PETw, Ar, smax, area, U, p_reg, K,
                           A_pre=np.repeat(np.array(runs)[:, None, :], K, axis=1),
                           keep=("q_low_mm", "q_peak_mm"))
        lo_r = sc_r["q_low_mm"][:, spin:].mean(1)
        pk_r = sc_r["q_peak_mm"][:, spin:].mean(1)
        exp_lo_r, exp_pk_r = lo_r @ area, pk_r @ area

        ha_added = area[j_idx] * 100.0 * np.maximum(0.0, eff["cover_after"].to_numpy() - eff["cover_before"].to_numpy())
        # Physical Soil Organic Carbon sequestration over scenario_years (10y) -> kt CO2e
        soc_t_c_ha_yr = 2.6 * (0.65 + 0.01 * clay[j_idx]) * np.maximum(0.35, 1.0 - soc_init[j_idx] / 120.0) * soc_mult
        soc_ktco2e = (ha_added * soc_t_c_ha_yr * float(Ys) * (44.0 / 12.0)) / 1000.0
        bio_score = (ha_added / 1000.0) * w_bio

        df_r = eff[["subbasin_id", "delta", "cover_before", "cover_after", "cropland_ha"]].copy()
        df_r.insert(2, "species_regime", r_name)
        df_r["run_id"] = cfg["run_id"]
        df_r["cost_musd"] = cost * cost_mult
        df_r["d_q_peak_exposure_pct"] = 100.0 * (exp_pk_r[r] - exp_pk_r[0]) / exp_pk_r[0]
        df_r["d_q_low_exposure_pct"] = 100.0 * (exp_lo_r[r] - exp_lo_r[0]) / exp_lo_r[0]
        df_r["d_q_peak_local_pct"] = 100.0 * (pk_r[r, j_idx] - pk_r[0, j_idx]) / pk_r[0, j_idx]
        df_r["d_q_low_local_pct"] = 100.0 * (lo_r[r, j_idx] - lo_r[0, j_idx]) / lo_r[0, j_idx]
        df_r["soc_gain_ktco2e"] = soc_ktco2e
        df_r["bio_local_score"] = bio_score
        df_r["eff_tau_ratio"] = 1.0 - 0.25 * euc_sh
        reg_frames.append(df_r)

    reg_all = pd.concat(reg_frames, ignore_index=True).drop_duplicates(["subbasin_id", "species_regime", "delta"])
    C.write_contract(reg_all, "scenario_effects_regimes", cfg)
    print(f"  scenario_effects_regimes: {len(reg_all)} rows across native/mixed/exotic regimes")


if __name__ == "__main__":
    main()
