"""Stage 00 - synthetic 'digital-twin' watershed with KNOWN ground truth.

Why: before touching real LSMS/HydroBASINS data, the pipeline must prove it can recover
(i) the maturation lag profile beta_k, (ii) the drought-insurance interaction lambda_k,
(iii) the canopy tipping threshold tau, and (iv) sub-basin heterogeneity kappa. This is a
simulation-based calibration of the *estimators*, and is reported as a robustness appendix.

Writes data/raw/* in exactly the schema that real-data adapters must produce
(see config/contracts.json "raw_*" and python/adapters_real.py), plus data/raw/ground_truth.csv.
Skipped when data_mode != synthetic.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
import hydro_model as hm

P_SEASON = np.array([0.01, 0.01, 0.03, 0.06, 0.10, 0.15, 0.20, 0.19, 0.13, 0.07, 0.03, 0.02])
PET_SEASON = np.array([0.09, 0.10, 0.11, 0.10, 0.09, 0.07, 0.06, 0.06, 0.07, 0.08, 0.08, 0.09])

TRUE_TAU = 0.55
THETA = 0.07          # yield semi-elasticity to standardised water balance
HET_TWI, HET_SLOPE = 0.35, -0.25


def true_beta(K):     # maturation profile: ~0 for k<2, saturating by k~5
    k = np.arange(K + 1)
    return 0.14 * C.logistic((k - 3.0) / 0.6)


def true_lambda(K):   # drought insurance: negative (S<0 is drought) once canopy matures
    k = np.arange(K + 1)
    return -0.08 * C.logistic((k - 3.5) / 0.6)


def build_network(rng, n, nreg):
    down = np.full(n, -1)
    region = np.zeros(n, int)
    depth = np.zeros(n, int)
    nchild = np.zeros(n, int)
    region[:nreg] = np.arange(nreg)
    for i in range(nreg, n):
        r = rng.integers(nreg)
        cand = np.where((region[:i] == r) & (nchild[:i] < 3))[0]
        cand = cand[(cand >= nreg) | (cand == r)]
        wts = 1.0 + depth[cand]
        j = rng.choice(cand, p=wts / wts.sum())
        down[i], region[i], depth[i] = j, r, depth[j] + 1
        nchild[j] += 1
    return down, region, depth


def main():
    cfg = C.cli_config("Generate synthetic raw data with known ground truth")
    if cfg["data_mode"] != "synthetic":
        print("data_mode != synthetic -> Stage 00 skipped (expects real data in data/raw)")
        return
    rng = np.random.default_rng(cfg["random_seed"])
    n, nreg, K = cfg["synth_n_subbasins"], cfg["synth_n_regions"], cfg["max_lag_years"]
    years = np.arange(cfg["first_year"], cfg["last_year"] + 1)
    Y = len(years)
    C.RAW.mkdir(parents=True, exist_ok=True)

    # ---------------- network & terrain
    down, region, depth = build_network(rng, n, nreg)
    ids = [f"SB{i + 1:04d}" for i in range(n)]
    slope = np.clip(2.0 + 2.2 * depth + rng.lognormal(0, 0.5, n), 0.5, 35)
    twi = 12.0 - 0.22 * slope + rng.normal(0, 0.8, n)
    area = np.clip(rng.lognormal(np.log(150), 0.5, n), 30, 800)
    clay = np.clip(rng.normal(30, 7, n), 10, 55)
    smax = np.clip(80 + 3.5 * clay + rng.normal(0, 15, n), 60, 300)
    soc = np.clip(rng.lognormal(np.log(18), 0.35, n), 4, 60)
    sub = pd.DataFrame({
        "subbasin_id": ids,
        "downstream_id": ["SINK" if d < 0 else ids[d] for d in down],
        "region_id": [f"R{r + 1}" for r in region],
        "area_km2": area, "mean_slope_deg": slope, "mean_twi": twi,
        "soil_smax_mm": smax, "soc_gkg": soc, "clay_pct": clay,
    })
    errs = C.validate_frame(sub, "raw_subbasins")
    assert not errs, errs
    sub.to_csv(C.RAW / "subbasins.csv", index=False, float_format="%.6g")

    # ---------------- climate (monthly)
    p_mean = 850 + 35 * depth + rng.normal(0, 60, n)
    reg_year = rng.normal(0, 0.18, (Y, nreg))
    mult = np.exp(reg_year[:, region] + rng.normal(0, 0.06, (Y, n)) - 0.5 * 0.19 ** 2)
    P = p_mean * mult[:, None, :] * P_SEASON[None, :, None] * rng.gamma(8, 1 / 8, (Y, 12, n))
    pet_mean = 1450 - 15 * depth + rng.normal(0, 30, n)
    pet_anom = 1 - 0.25 * (mult - 1) + rng.normal(0, 0.02, (Y, n))
    PET = pet_mean * pet_anom[:, None, :] * PET_SEASON[None, :, None]
    yy, mm, bb = np.meshgrid(years, np.arange(1, 13), np.arange(n), indexing="ij")
    clim = pd.DataFrame({"subbasin_id": np.array(ids)[bb.ravel()], "year": yy.ravel(), "month": mm.ravel(),
                         "precip_mm": P.ravel(), "pet_mm": PET.ravel()})
    clim.to_csv(C.RAW / "climate_monthly.csv", index=False, float_format="%.5g")
    P2, PET2 = P.reshape(12 * Y, n), PET.reshape(12 * Y, n)
    ann = clim.groupby(["subbasin_id", "year"], as_index=False)[["precip_mm", "pet_mm"]].sum()
    ann["spei"] = C.spei_like(ann)
    S = ann.pivot(index="year", columns="subbasin_id", values="spei")[ids].to_numpy()

    # ---------------- staggered riparian/agroforestry programme -> canopy share
    zs = (slope - slope.mean()) / slope.std()
    adopter = rng.random(n) < C.logistic(0.4 + 0.5 * zs)       # selection on (time-invariant) terrain
    adopt_year = np.where(adopter, rng.integers(2005, 2021, n), -1)
    base = rng.uniform(0.04, 0.25, n)
    gain = rng.uniform(0.15, 0.65, n)
    t = years[:, None]
    cf = base + 0.002 * (t - years[0]) + np.cumsum(rng.normal(0, 0.006, (Y, n)), axis=0)
    since = np.where(adopter & (t >= adopt_year), t - adopt_year + 1, 0)
    prog = gain * (1 - np.exp(-since / 2.5))
    A = np.clip(cf + prog + rng.normal(0, 0.012, (Y, n)), 0.01, 0.95)
    A_cf = np.clip(cf, 0.01, 0.95)
    cov = pd.DataFrame({"subbasin_id": np.repeat([ids], Y, 0).ravel(), "year": np.repeat(years, n),
                        "agro_cover_share": A.ravel()})
    cov.to_csv(C.RAW / "landcover_annual.csv", index=False, float_format="%.6g")
    pd.DataFrame({"subbasin_id": ids, "adopt_year": np.where(adopter, adopt_year, np.nan)}).to_csv(
        C.RAW / "program_adoption.csv", index=False, float_format="%.0f")

    # ---------------- 'observed' gauges from the TRUE simulator + measurement error
    U = C.upstream_matrix(ids, list(sub["downstream_id"]))
    p_true = hm.params_from_config(cfg, tau=TRUE_TAU)
    sim = hm.simulate(P2, PET2, A, smax, area, U, p_true, K)
    gauged = rng.random(n) < cfg["synth_gauged_share"]
    rows = []
    for j in np.where(gauged)[0]:
        for y in range(3, Y):
            rows.append((ids[j], years[y], sim["q_low_mm"][0, y, j] * rng.lognormal(0, 0.08),
                         sim["q_peak_mm"][0, y, j] * rng.lognormal(0, 0.08)))
    pd.DataFrame(rows, columns=["subbasin_id", "year", "q_low_obs_mm", "q_peak_obs_mm"]).to_csv(
        C.RAW / "gauge_obs.csv", index=False, float_format="%.6g")

    # ---------------- survey clusters (displaced GPS) and household panel
    m_b = np.clip(1 + HET_TWI * (twi - twi.mean()) / twi.std() + HET_SLOPE * zs, 0.1, None)
    beta, lam = true_beta(K), true_lambda(K)
    ncl, nhh = cfg["synth_clusters_per_subbasin"], cfg["synth_hh_per_cluster"]
    cl_rows, clc_rows, hh_rows = [], [], []
    region_year = rng.normal(0, 0.06, (Y, nreg))
    sy0 = cfg["survey_first_year"]
    survey_idx = np.where(years >= sy0)[0]
    att_rows = []
    for j in range(n):
        for c in range(ncl):
            cid = f"CL{j + 1:04d}{c + 1}"
            cl_rows.append((cid, ids[j], cfg["cluster_buffer_km"],
                            float(np.clip(slope[j] * rng.lognormal(0, 0.15), 0.2, 45)),
                            float(twi[j] + rng.normal(0, 0.4)), float(soc[j] * rng.lognormal(0, 0.1)),
                            float(np.clip(clay[j] + rng.normal(0, 2), 5, 60))))
            for y in range(Y):
                clc_rows.append((cid, years[y], float(np.clip(A[y, j] + rng.normal(0, 0.03), 0, 1))))
            for h in range(nhh):
                hid = f"HH{j + 1:04d}{c + 1}{h + 1:02d}"
                alpha = rng.normal(0, 0.4)
                fsize0 = rng.lognormal(0, 0.5)
                pslope = float(np.clip(slope[j] * rng.lognormal(0, 0.3), 0.1, 45))
                for y in survey_idx:
                    if rng.random() < 0.02:     # random attrition
                        continue
                    fs = fsize0 * rng.lognormal(0, 0.05)
                    fert = rng.gamma(2, 25)
                    lagA = A[y - np.arange(K + 1), j]
                    nbs = m_b[j] * (beta @ lagA) + (lam @ lagA) * S[y, j]
                    yld = (7.0 + alpha + region_year[y, region[j]] + nbs + THETA * S[y, j]
                           - 0.15 * np.log(fs) + 0.002 * fert - 0.01 * pslope + rng.normal(0, 0.25))
                    hh_rows.append((hid, cid, int(years[y]), yld, fs, fert, pslope))
                    if adopter[j]:
                        lagcf = A_cf[y - np.arange(K + 1), j]
                        att_rows.append((years[y] - adopt_year[j], m_b[j] * (beta @ (lagA - lagcf))))
    pd.DataFrame(cl_rows, columns=["cluster_id", "subbasin_id", "buffer_km", "buffer_slope_deg", "buffer_twi",
                                   "buffer_soc_gkg", "buffer_clay_pct"]).to_csv(C.RAW / "clusters.csv", index=False,
                                                                                 float_format="%.6g")
    pd.DataFrame(clc_rows, columns=["cluster_id", "year", "buffer_agro_share"]).to_csv(
        C.RAW / "cluster_cover_annual.csv", index=False, float_format="%.6g")
    hh = pd.DataFrame(hh_rows, columns=["hh_id", "cluster_id", "year", "log_yield_ha", "farm_size_ha",
                                        "fert_kg_ha", "plot_slope_deg"])
    errs = C.validate_frame(hh, "raw_household_panel")
    assert not errs, errs
    hh.to_csv(C.RAW / "household_panel.csv", index=False, float_format="%.6g")

    # ---------------- ground truth (for recovery checks in R Stage 08)
    sum_beta = beta.sum()
    gt = [("beta", k, beta[k]) for k in range(K + 1)]
    gt += [("lambda", k, lam[k]) for k in range(K + 1)]
    gt += [("cum_beta", k, beta[:k + 1].sum()) for k in range(K + 1)]
    gt += [("theta", 0, THETA), ("tau", 0, TRUE_TAU), ("kappa_mu", 0, sum_beta),
           ("kappa_z_slope", 0, HET_SLOPE * sum_beta), ("kappa_z_twi", 0, HET_TWI * sum_beta)]
    att = pd.DataFrame(att_rows, columns=["e", "att"])
    att["e"] = att["e"].clip(-4, 6)
    for e, v in att.groupby("e")["att"].mean().items():
        gt.append(("att_e", int(e), v))
    pd.DataFrame(gt, columns=["param", "k", "value"]).to_csv(C.RAW / "ground_truth.csv", index=False,
                                                              float_format="%.8g")
    print(f"  synthetic world: {n} sub-basins, {adopter.sum()} adopters, {gauged.sum()} gauged, "
          f"{len(hh):,} household-years; true tau={TRUE_TAU}")


if __name__ == "__main__":
    main()
