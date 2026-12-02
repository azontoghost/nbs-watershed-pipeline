"""Track B Open Empirical Yield Panel & Causality Validation (HarvestStat Africa v1.2).

Spatially links harmonized sub-national crop yields (HarvestStat Africa v1.2,
Kenyan counties overlapping the Nzoia River Basin, 2005-2023) to continuous annual
sub-basin satellite tree cover (Sentinel-2 + MODIS NDVI), ERA5 precipitation/PET,
and SPEI-12 drought anomalies.

Estimates two-way fixed effects (county x crop FE + year FE, cluster-robust SEs)
distributed-lag maturation (M1), SPEI drought-insurance interaction (M2), and
placebo pre-trend falsification (M3) models to benchmark the synthetic SBC
assumptions against real public agricultural statistics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

import common as C
import opensource_econometrics as oe


def _raw_dir_for_slug(slug: str) -> Path:
    man = C.ROOT / "results" / slug / "ingestion_manifest.json"
    if man.exists():
        bid = json.loads(man.read_text(encoding="utf-8")).get("basin_id", "").lower()
        if bid and (C.ROOT / "data" / f"raw_{bid}").exists():
            return C.ROOT / "data" / f"raw_{bid}"
    cand = C.ROOT / "data" / f"raw_{slug}"
    return cand if cand.exists() else C.RAW


def estimate_panel_yield_suite(
    panel: pd.DataFrame,
    cluster_col: str = "fnid",
    max_lag: int = 5,
    model_prefix: str = "open",
) -> list[dict]:
    """Run distributed-lag, drought-interaction, placebo-lead, and mature-canopy FE models."""
    yr_dummies = pd.get_dummies(panel["year"], drop_first=True, dtype=float)
    y_vec = panel["log_yield"].to_numpy(float)
    entities = panel["entity_id"].to_numpy()
    clusters = panel[cluster_col].to_numpy()

    est_rows = []
    # M1: Distributed Lag (0..K)
    lag_cols = [f"A_L{k}" for k in range(max_lag + 1)]
    X1_cols = lag_cols + ["spei_12"]
    X1 = np.column_stack([panel[X1_cols].to_numpy(float), yr_dummies.to_numpy(float)])
    y_t, X_t = oe.fe_within_transform(y_vec, X1, entities)
    b1, se1, cil1, cih1, V1, _, n_obs, g_clust = oe.cluster_robust_ols(
        y_t, X_t, clusters, df_absorb=panel["entity_id"].nunique()
    )
    crit = stats.t.ppf(0.975, df=max(g_clust - 1, 1))
    for k in range(max_lag + 1):
        est_rows.append({
            "model_id": f"{model_prefix}_dl_fe", "term_name": f"L{k}.tree_cover", "lag_k": k,
            "estimate": round(float(b1[k]), 4), "se": round(float(se1[k]), 4),
            "ci_low": round(float(cil1[k]), 4), "ci_high": round(float(cih1[k]), 4),
            "n_obs": int(n_obs), "n_clusters": int(g_clust),
        })
    w_cum = np.zeros(len(b1))
    w_cum[:max_lag + 1] = 1.0
    cb1 = float(w_cum @ b1)
    cse1 = float(np.sqrt(max(float(w_cum @ V1 @ w_cum), 0.0)))
    est_rows.append({
        "model_id": f"{model_prefix}_dl_fe", "term_name": "cum.tree_cover_0_5", "lag_k": max_lag,
        "estimate": round(cb1, 4), "se": round(cse1, 4),
        "ci_low": round(cb1 - crit * cse1, 4), "ci_high": round(cb1 + crit * cse1, 4),
        "n_obs": int(n_obs), "n_clusters": int(g_clust),
    })

    # M2: Drought-Insurance Interaction (Normal SPEI=0 vs Drought SPEI=-1.5)
    work = panel.copy()
    for k in range(max_lag + 1):
        work[f"AxS_L{k}"] = work[f"A_L{k}"] * work["spei_12"]
    inter_cols = [f"AxS_L{k}" for k in range(max_lag + 1)]
    X2 = np.column_stack([work[lag_cols + inter_cols + ["spei_12"]].to_numpy(float), yr_dummies.to_numpy(float)])
    y_t2, X_t2 = oe.fe_within_transform(y_vec, X2, entities)
    b2, se2, cil2, cih2, V2, _, n2, g2 = oe.cluster_robust_ols(
        y_t2, X_t2, clusters, df_absorb=work["entity_id"].nunique()
    )
    crit2 = stats.t.ppf(0.975, df=max(g2 - 1, 1))
    wn = np.zeros(len(b2)); wn[:max_lag + 1] = 1.0
    wd = np.zeros(len(b2)); wd[:max_lag + 1] = 1.0; wd[max_lag + 1: 2 * (max_lag + 1)] = -1.5
    wi = np.zeros(len(b2)); wi[max_lag + 1: 2 * (max_lag + 1)] = 1.0
    for nm, wv in [("cum.normal_spei0", wn), ("cum.drought_spei_m1.5", wd), ("cum.interaction_0_5", wi)]:
        est_v = float(wv @ b2)
        se_v = float(np.sqrt(max(float(wv @ V2 @ wv), 0.0)))
        est_rows.append({
            "model_id": f"{model_prefix}_dl_shock", "term_name": nm, "lag_k": max_lag,
            "estimate": round(est_v, 4), "se": round(se_v, 4),
            "ci_low": round(est_v - crit2 * se_v, 4), "ci_high": round(est_v + crit2 * se_v, 4),
            "n_obs": int(n2), "n_clusters": int(g2),
        })

    # M3: Placebo Future Lead Falsification (F1, F2)
    p3 = work.dropna(subset=["A_F1", "A_F2"]).copy()
    if len(p3) >= 30 and p3[cluster_col].nunique() >= 4:
        yr3 = pd.get_dummies(p3["year"], drop_first=True, dtype=float)
        X3 = np.column_stack([p3[["A_F2", "A_F1"] + lag_cols + ["spei_12"]].to_numpy(float), yr3.to_numpy(float)])
        y_t3, X_t3 = oe.fe_within_transform(p3["log_yield"].to_numpy(float), X3, p3["entity_id"].to_numpy())
        b3, se3, cil3, cih3, _, _, n3, g3 = oe.cluster_robust_ols(
            y_t3, X_t3, p3[cluster_col].to_numpy(), df_absorb=p3["entity_id"].nunique()
        )
        for idx_f, nm_f, lk in [(0, "F2.placebo_lead", -2), (1, "F1.placebo_lead", -1)]:
            est_rows.append({
                "model_id": f"{model_prefix}_dl_leads", "term_name": nm_f, "lag_k": lk,
                "estimate": round(float(b3[idx_f]), 4), "se": round(float(se3[idx_f]), 4),
                "ci_low": round(float(cil3[idx_f]), 4), "ci_high": round(float(cih3[idx_f]), 4),
                "n_obs": int(n3), "n_clusters": int(g3),
            })

    # M4: Parsimonious Mature Canopy Index (mean lags 3..5) x Drought Interaction
    work["A_mature"] = work[[f"A_L{k}" for k in range(3, max_lag + 1)]].mean(axis=1)
    work["Am_x_S"] = work["A_mature"] * work["spei_12"]
    X4 = np.column_stack([work[["A_L0", "A_mature", "Am_x_S", "spei_12"]].to_numpy(float), yr_dummies.to_numpy(float)])
    y_t4, X_t4 = oe.fe_within_transform(y_vec, X4, entities)
    b4, se4, cil4, cih4, _, _, n4, g4 = oe.cluster_robust_ols(
        y_t4, X_t4, clusters, df_absorb=work["entity_id"].nunique()
    )
    for idx_m, nm_m in [(0, "L0.contemp_tree"), (1, "mature_tree_3_5"), (2, "mature_x_spei12"), (3, "spei_12")]:
        est_rows.append({
            "model_id": f"{model_prefix}_mature", "term_name": nm_m, "lag_k": 3 if "mature" in nm_m else 0,
            "estimate": round(float(b4[idx_m]), 4), "se": round(float(se4[idx_m]), 4),
            "ci_low": round(float(cil4[idx_m]), 4), "ci_high": round(float(cih4[idx_m]), 4),
            "n_obs": int(n4), "n_clusters": int(g4),
        })
    return est_rows


def run_open_yield_benchmark(
    basin_slugs: tuple[str, ...] = ("nzoia_lake_victoria", "upper_tana_kenya"),
    products: tuple[str, ...] = ("Maize", "Beans (mixed)"),
    max_lag: int = 5,
) -> dict:
    hs_csv = C.ROOT / "data" / "cache" / "harveststat" / "hvstat_africa_data_v1.2.csv"
    hs_gpkg = C.ROOT / "data" / "cache" / "harveststat" / "hvstat_africa_boundary_v1.2.gpkg"
    if not hs_csv.exists() or not hs_gpkg.exists():
        raise FileNotFoundError(f"Missing HarvestStat files in {hs_csv.parent}")

    bnd = gpd.read_file(hs_gpkg)
    bnd_p = bnd[bnd["country"] == "Kenya"][["fnid", "admin_1", "geometry"]].to_crs("EPSG:32636")

    inter_frames, sy_frames = [], []
    used_basins = []
    for slug in basin_slugs:
        sub_gpkg = _raw_dir_for_slug(slug) / "basin_subbasins.gpkg"
        panel_csv = C.ROOT / "results" / slug / "subbasin_year_panel.csv"
        if not (sub_gpkg.exists() and panel_csv.exists()):
            continue
        bas = gpd.read_file(sub_gpkg)
        bas["subbasin_id"] = bas["subbasin_id"].astype(str)
        bas_p = bas[["subbasin_id", "geometry"]].to_crs("EPSG:32636")
        ov = gpd.overlay(bnd_p, bas_p, how="intersection")
        ov["overlap_km2"] = ov.geometry.area / 1e6
        ov = ov[ov["overlap_km2"] >= 10.0].copy()
        if not ov.empty:
            inter_frames.append(ov)
            sy_i = pd.read_csv(panel_csv, dtype={"subbasin_id": str})
            sy_frames.append(sy_i)
            used_basins.append(slug)

    if not inter_frames:
        raise RuntimeError("No calibrated Kenya basin snapshots overlapped HarvestStat counties.")

    inter = pd.concat(inter_frames, ignore_index=True).drop_duplicates(["fnid", "subbasin_id"])
    tot_w = inter.groupby("fnid")["overlap_km2"].transform("sum")
    inter["wt"] = inter["overlap_km2"] / tot_w

    sy = pd.concat(sy_frames, ignore_index=True).drop_duplicates(["subbasin_id", "year"])
    sy = sy.sort_values(["subbasin_id", "year"]).copy()
    for k in range(max_lag + 1):
        sy[f"A_L{k}"] = sy.groupby("subbasin_id")["agro_cover_share"].shift(k)
    sy["A_F1"] = sy.groupby("subbasin_id")["agro_cover_share"].shift(-1)
    sy["A_F2"] = sy.groupby("subbasin_id")["agro_cover_share"].shift(-2)

    m = inter[["fnid", "admin_1", "subbasin_id", "wt"]].merge(sy, on="subbasin_id", how="inner")
    wcols = ["agro_cover_share", "spei_12", "precip_mm", "pet_mm", "A_F1", "A_F2"] + [f"A_L{k}" for k in range(max_lag + 1)]
    for c in wcols:
        m[c] = m[c] * m["wt"]
    county_yr = m.groupby(["fnid", "admin_1", "year"], as_index=False)[wcols].sum(min_count=1)
    # Restore proper weight normalization where leads/lags are valid
    for k in range(max_lag + 1):
        valid_w = m.loc[m[f"A_L{k}"].notna()].groupby(["fnid", "year"])["wt"].sum().rename(f"_w{k}").reset_index()
        county_yr = county_yr.merge(valid_w, on=["fnid", "year"], how="left")
        county_yr[f"A_L{k}"] = county_yr[f"A_L{k}"] / county_yr[f"_w{k}"]
        county_yr.drop(columns=[f"_w{k}"], inplace=True)

    # Load HarvestStat Kenya yields (keep qc_flag == 0 clean records in 2005-2023)
    hs = pd.read_csv(hs_csv)
    ys = hs[(hs["country"] == "Kenya") & (hs["fnid"].isin(inter["fnid"].unique()))
            & (hs["product"].isin(products)) & (hs["harvest_year"].between(2005, 2023))
            & (hs["yield"] > 0)].copy()
    if "qc_flag" in ys.columns:
        ys = ys[ys["qc_flag"] == 0].copy()
    ys["year"] = ys["harvest_year"].astype(int)
    # Average across short/long seasons within county-crop-year if multiple seasons exist
    ys_agg = ys.groupby(["fnid", "admin_1", "product", "year"], as_index=False).agg(
        yield_t_ha=("yield", "mean"),
        area_ha=("area", "sum"),
    )
    ys_agg["log_yield"] = np.log(ys_agg["yield_t_ha"])
    ys_agg["entity_id"] = ys_agg["fnid"] + "_" + ys_agg["product"]

    panel = ys_agg.merge(county_yr, on=["fnid", "admin_1", "year"], how="inner")
    panel = panel.dropna(subset=[f"A_L{max_lag}", "log_yield", "spei_12"]).sort_values(["entity_id", "year"]).copy()

    # Econometric estimations: County x Crop FE + Year FE, clustered by county (fnid)
    est_rows = estimate_panel_yield_suite(panel, cluster_col="fnid", max_lag=max_lag, model_prefix="open")
    panel["A_mature"] = panel[[f"A_L{k}" for k in range(3, max_lag + 1)]].mean(axis=1)
    panel["Am_x_S"] = panel["A_mature"] * panel["spei_12"]

    out_dir = C.OUT / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_dir / "empirical_yield_panel.csv", index=False, float_format="%.6g")
    est_df = pd.DataFrame(est_rows)
    est_df.to_csv(out_dir / "empirical_yield_estimates.csv", index=False)

    summary = {
        "source": "HarvestStat Africa v1.2 (Kenyan Catchment Counties) + Sentinel-2/MODIS + ERA5",
        "basins_included": used_basins,
        "counties": sorted(panel["admin_1"].unique().tolist()),
        "n_counties": int(panel["fnid"].nunique()),
        "products": sorted(panel["product"].unique().tolist()),
        "n_obs": int(len(panel)),
        "year_range": [int(panel["year"].min()), int(panel["year"].max())],
        "estimates": est_rows,
    }
    (out_dir / "empirical_yield_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [OPEN YIELDS] {summary['n_obs']} county-crop-years across {summary['n_counties']} counties "
          f"({summary['year_range'][0]}-{summary['year_range'][1]}) -> empirical_yield_summary.json")
    for row in est_rows:
        if row["term_name"].startswith(("cum.", "F")):
            print(f"    {row['model_id']:14s} {row['term_name']:22s}: {row['estimate']:+.4f} (SE={row['se']:.4f})")
    return summary


if __name__ == "__main__":
    run_open_yield_benchmark()
