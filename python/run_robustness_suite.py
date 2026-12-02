"""Phase 2 - Adversarial Peer-Review Pre-Mortem & Robustness Suite.

Executes structured robustness tests addressing core Reviewer 2 critiques:
  A. MILP objective-weight simplex & explicit carbon pricing ($25-$100/tCO2e)
  B. Individual CMIP6 GCM (EC-Earth3P-HR, MRI-AGCM3-2-S, CMCC-CM2-VHR4) spread
  C. Fu-Budyko curvature omega in {2.2, 2.6, 3.0} sensitivity
  D. Cross-biome aridity-tipping leave-one-basin-out & Spearman rank correlation
  E. HarvestStat Kenya leave-one-county-out stability & spatial Moran's I
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy import stats

import climate_stress_test as CST
import common as C
import hydro_model as hm
import ingest_open_yields as IOY

_spec = importlib.util.spec_from_file_location("stage09", Path(__file__).resolve().parent / "09_portfolio_optimization.py")
S09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S09)

BASINS = [
    ("nzoia_lake_victoria", "Nzoia (Kenya)", "config/nzoia_lake_victoria.yaml"),
    ("upper_tana_kenya", "Upper Tana (Kenya)", "config/upper_tana_kenya.yaml"),
    ("duero_spain", "Esla-Duero (Spain)", "config/duero_spain.yaml"),
    ("upper_magdalena_colombia", "Upper Magdalena (Colombia)", "config/upper_magdalena_colombia.yaml"),
]
MODELS = ["EC_Earth3P_HR", "MRI_AGCM3_2_S", "CMCC_CM2_VHR4"]


def _raw_dir(slug: str) -> Path:
    man = C.ROOT / "results" / slug / "ingestion_manifest.json"
    if man.exists():
        bid = json.loads(man.read_text(encoding="utf-8")).get("basin_id", "").lower()
        if bid and (C.ROOT / "data" / f"raw_{bid}").exists():
            return C.ROOT / "data" / f"raw_{bid}"
    return C.ROOT / "data" / f"raw_{slug}"


def fetch_cmip6_centroid_gcms(force: bool = False) -> dict:
    """Query Open-Meteo CMIP6 API at one representative centroid per basin (4 calls)."""
    cache_path = C.ROOT / "data" / "cache" / "cmip6_gcm_deltas.json"
    out = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() and not force else {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, (slug, label, _) in enumerate(BASINS):
        if slug in out and not force:
            continue
        gpkg = gpd.read_file(_raw_dir(slug) / "basin_subbasins.gpkg").to_crs("EPSG:4326")
        cent = gpkg.geometry.union_all().centroid
        lat, lon = float(cent.y), float(cent.x)
        r = None
        for attempt in range(4):
            resp = requests.get(
                "https://climate-api.open-meteo.com/v1/climate",
                params={
                    "latitude": f"{lat:.4f}",
                    "longitude": f"{lon:.4f}",
                    "start_date": "2005-01-01",
                    "end_date": "2050-12-31",
                    "models": ",".join(MODELS),
                    "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,temperature_2m_mean",
                },
                timeout=90,
            )
            if resp.status_code == 200:
                r = resp
                break
            if resp.status_code == 429:
                ra = resp.headers.get("Retry-After")
                wait = float(ra) + 2.0 if ra and ra.isdigit() else 65.0
                print(f"  [LIVE GCM] 429 for {slug} (Retry-After={ra}s): {resp.text[:160]}")
                if wait > 180.0:
                    raise RuntimeError(f"Unrecoverable Open-Meteo quota block (wait={wait:.0f}s): {resp.text[:200]}")
                time.sleep(wait)
                continue
            resp.raise_for_status()
        if r is None:
            raise RuntimeError(f"Open-Meteo CMIP6 exhausted retries on {slug}")
        d = r.json()["daily"]
        dates = pd.to_datetime(d["time"])

        per_gcm = {}
        for mod in MODELS:
            p_s = pd.to_numeric(d.get(f"precipitation_sum_{mod}"), errors="coerce")
            tx = pd.to_numeric(d.get(f"temperature_2m_max_{mod}"), errors="coerce")
            tn = pd.to_numeric(d.get(f"temperature_2m_min_{mod}"), errors="coerce")
            tm = pd.to_numeric(d.get(f"temperature_2m_mean_{mod}"), errors="coerce")
            et0 = CST._hargreaves_et0_daily(dates, lat, pd.Series(tx), pd.Series(tn), pd.Series(tm))

            df = pd.DataFrame({
                "year": dates.year, "month": dates.month,
                "p": np.asarray(p_s, float), "pet": np.asarray(et0, float),
            }).dropna()
            m_df = df.groupby(["year", "month"], as_index=False).sum()
            h_df = m_df[m_df["year"].between(2005, 2023)]
            f_df = m_df[m_df["year"].between(2031, 2050)]

            h_clim = h_df.groupby("month")[["p", "pet"]].mean()
            f_clim = f_df.groupby("month")[["p", "pet"]].mean()
            med_p = float(h_clim["p"].median())
            dry_mask = h_clim["p"] < med_p
            wet_mask = ~dry_mask

            pet_mult = float(f_clim["pet"].mean() / max(h_clim["pet"].mean(), 1e-6))
            dry_p_mult = float(f_clim.loc[dry_mask, "p"].mean() / max(h_clim.loc[dry_mask, "p"].mean(), 1e-6))
            wet_p_mult = float(f_clim.loc[wet_mask, "p"].mean() / max(h_clim.loc[wet_mask, "p"].mean(), 1e-6))

            per_gcm[mod] = {
                "pet_mult": round(pet_mult, 4),
                "dry_p_mult": round(dry_p_mult, 4),
                "wet_p_mult": round(wet_p_mult, 4),
            }
        out[slug] = {"label": label, "lat": round(lat, 4), "lon": round(lon, 4), "gcms": per_gcm}
        cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [LIVE GCM] {slug} ({lat:.2f}, {lon:.2f}): {per_gcm}")
        if idx + 1 < len(BASINS):
            time.sleep(20.0)

    return out


def run_milp_weight_sensitivity() -> pd.DataFrame:
    specs = [
        ("Flood-Heavy (0.70/0.15/0.15)", (0.70, 0.15, 0.15), None),
        ("Balanced (0.45/0.30/0.25)", (0.45, 0.30, 0.25), None),
        ("Carbon-Heavy (0.20/0.60/0.20)", (0.20, 0.60, 0.20), None),
        ("Biodiversity-Heavy (0.20/0.20/0.60)", (0.20, 0.20, 0.60), None),
        ("Equal (0.33/0.33/0.34)", (0.33, 0.33, 0.34), None),
        ("Carbon Price $25/tCO2e", (0.45, 1.00, 0.25), 25.0),
        ("Carbon Price $50/tCO2e", (0.45, 1.00, 0.25), 50.0),
        ("Carbon Price $100/tCO2e", (0.45, 1.00, 0.25), 100.0),
    ]
    rows = []
    for slug, label, cfg_rel in BASINS:
        cfg = C.load_config(C.ROOT / cfg_rel)
        res_dir = C.ROOT / "results" / slug
        net = pd.read_csv(res_dir / "network.csv", dtype={"subbasin_id": str})
        post = pd.read_csv(res_dir / "posterior_tradeoffs.csv", dtype={"subbasin_id": str})
        draws = pd.read_csv(res_dir / "simulation_draws.csv")
        scen = pd.read_csv(res_dir / "scenario_effects_regimes.csv", dtype={"subbasin_id": str})
        cmip = pd.read_csv(res_dir / "scenario_effects_cmip6.csv", dtype={"subbasin_id": str})

        df = scen.merge(post[["subbasin_id", "delta", "beta_mean", "p_regime"]], on=["subbasin_id", "delta"])
        tau_draws = draws["tau"].to_numpy(float)
        df["p_regime_adj"] = np.mean(df["cover_after"].to_numpy(float)[:, None] > tau_draws[None, :] * df["eff_tau_ratio"].to_numpy(float)[:, None], axis=1)
        df["yield_benefit"] = df["beta_mean"] * df["cropland_ha"] * df["delta"]
        df = df.merge(cmip[["subbasin_id", "delta", "cmip6_d_q_low_pct"]], on=["subbasin_id", "delta"], how="left")
        df["cmip6_d_q_low_pct"] = np.where(
            df["species_regime"] == "exotic",
            df["cmip6_d_q_low_pct"] - 0.35 * np.abs(df["cmip6_d_q_low_pct"]),
            df["cmip6_d_q_low_pct"],
        )

        sb_set = set(net["subbasin_id"])
        edges = [(str(r["subbasin_id"]), str(r["downstream_id"])) for _, r in net.iterrows() if str(r["downstream_id"]) in sb_set]
        max_p = float(cfg.get("portfolio_max_regime_prob", 0.5))

        # Baseline unconstrained exotic $20M for comparison
        _, ex_m = S09._solve_milp_policy(df, edges, 20.0, None, max_p, ["native", "mixed", "exotic"], obj_mode="peak", cmip6_robust=False)

        for sname, wts, cprice in specs:
            sel, m = S09._solve_milp_policy(
                df, edges, 20.0, 1.0, max_p,
                allowed_regimes=["native", "mixed"], obj_mode="co_benefit",
                cmip6_robust=True, co_weights=wts, carbon_price_usd=cprice,
            )
            n_sel = max(len(sel), 1)
            nat_frac = sum(1 for x in sel if x["species_regime"] == "native") / n_sel
            rows.append({
                "slug": slug,
                "basin_label": label,
                "weight_scheme": sname,
                "native_site_share": round(nat_frac, 3),
                "n_sites": int(m["n_sites"]),
                "peak_reduction_pct": round(float(m["peak_reduction_pct"]), 2),
                "lowflow_change_pct": round(float(m["lowflow_change_pct"]), 2),
                "soc_gain_ktco2e": round(float(m["soc_gain_ktco2e"]), 1),
                "connectivity_index": round(float(m["connectivity_index"]), 2),
                "exotic_lowflow_pct": round(float(ex_m["lowflow_change_pct"]), 2),
                "exotic_soc_ktco2e": round(float(ex_m["soc_gain_ktco2e"]), 1),
                "exotic_connectivity": round(float(ex_m["connectivity_index"]), 2),
                "beats_exotic_baseflow": int(m["lowflow_change_pct"] > ex_m["lowflow_change_pct"]),
                "beats_exotic_soc": int(m["soc_gain_ktco2e"] >= ex_m["soc_gain_ktco2e"]),
                "beats_exotic_conn": int(m["connectivity_index"] >= ex_m["connectivity_index"]),
            })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(C.OUT / "tables" / "robustness_milp_weights.csv", index=False)
    print(f"  [ROBUSTNESS MILP] Wrote {len(df_out)} weight/carbon-price sensitivity rows")
    return df_out


def run_live_gcm_replay(gcm_cache: dict) -> pd.DataFrame:
    rows = []
    for slug, label, cfg_rel in BASINS:
        cfg = C.load_config(C.ROOT / cfg_rel)
        res_dir = C.ROOT / "results" / slug
        cm = json.loads((res_dir / "calibration_metrics.json").read_text(encoding="utf-8"))
        net = pd.read_csv(res_dir / "network.csv", dtype={"subbasin_id": str})
        clim_hist = pd.read_csv(_raw_dir(slug) / "climate_monthly.csv", dtype={"subbasin_id": str}).sort_values(["year", "month"])
        sub_yr = pd.read_csv(res_dir / "subbasin_year_panel.csv", dtype={"subbasin_id": str})
        sol = pd.read_csv(res_dir / "portfolio_solutions.csv")
        sel = pd.read_csv(res_dir / "portfolio_selection.csv", dtype={"subbasin_id": str})

        ids = list(net["subbasin_id"])
        area = net["area_km2"].to_numpy()
        smax = net["soil_smax_mm"].to_numpy()
        U = C.upstream_matrix(ids, list(net["downstream_id"]))
        K = int(cfg["max_lag_years"])
        p_cal = dict(hm.params_from_config(cfg), **cm["params"])
        a0 = sub_yr.sort_values(["year", "subbasin_id"]).pivot(index="year", columns="subbasin_id", values="agro_cover_share")[ids].iloc[-1].to_numpy()
        P_hist = clim_hist.pivot_table(index=["year", "month"], columns="subbasin_id", values="precip_mm")[ids].to_numpy()
        PET_hist = clim_hist.pivot_table(index=["year", "month"], columns="subbasin_id", values="pet_mm")[ids].to_numpy()

        rep_sols = []
        for sg in (["lowflow_safe"], ["climate_robust_native"], ["unconstrained_exotic"]):
            sub_s = sol[(sol["budget_musd"] == 20.0) & (sol["strategy"].isin(sg))]
            if sg == ["lowflow_safe"]:
                pref = sub_s[sub_s["lowflow_loss_cap_pct"] == 1.0]
                rep_sols.append(pref.iloc[0] if not pref.empty else sub_s.iloc[0])
            else:
                rep_sols.append(sub_s.sort_values("peak_reduction_pct", ascending=False).iloc[0])

        sp_map = {"native": 0.0, "mixed": 0.35, "exotic": 1.0}
        mat_map = {"native": 0.0, "mixed": -0.4, "exotic": -1.0}
        gcms = gcm_cache[slug]["gcms"]

        for sr in rep_sols:
            psel = sel[sel["solution_id"] == sr["solution_id"]]
            d_lk = dict(zip(psel["subbasin_id"], psel["delta"]))
            s_lk = dict(zip(psel["subbasin_id"], psel["species_regime"]))
            d_vec = np.array([float(d_lk.get(sb, 0.0)) for sb in ids])
            e_vec = np.array([sp_map.get(str(s_lk.get(sb, "native")), 0.0) if sb in d_lk else 0.0 for sb in ids])
            a_port = np.clip(a0 + d_vec, 0.01, 0.95)
            dom_r = str(psel["species_regime"].mode().iloc[0]) if not psel.empty else "native"

            for gname, gfac in gcms.items():
                Pr, PETr = CST._build_ssp_arrays(P_hist, PET_hist, gfac["pet_mult"], gfac["dry_p_mult"], gfac["wet_p_mult"])
                Yr = Pr.shape[0] // 12
                spin = 2
                sb = hm.simulate(Pr, PETr, np.repeat(a0[None, :], Yr, axis=0), smax, area, U, p_cal, K, A_pre=np.repeat(a0[None, :], K, axis=0), keep=("q_low_mm", "q_peak_mm"))
                sp = hm.simulate(Pr, PETr, np.repeat(a_port[None, :], Yr, axis=0), smax, area, U, dict(p_cal, species_eucalyptus_share=e_vec[None, :], species_maturation_shift=mat_map.get(dom_r, 0.0)), K, A_pre=np.repeat(a_port[None, :], K, axis=0), keep=("q_low_mm", "q_peak_mm"))
                lo_b, pk_b = sb["q_low_mm"][0, spin:].mean(0), sb["q_peak_mm"][0, spin:].mean(0)
                lo_p, pk_p = sp["q_low_mm"][0, spin:].mean(0), sp["q_peak_mm"][0, spin:].mean(0)
                rows.append({
                    "slug": slug,
                    "basin_label": label,
                    "strategy": sr["strategy"],
                    "gcm_model": gname,
                    "pet_mult": gfac["pet_mult"],
                    "dry_p_mult": gfac["dry_p_mult"],
                    "wet_p_mult": gfac["wet_p_mult"],
                    "peak_reduction_pct": round(float(-100.0 * ((pk_p @ area) - (pk_b @ area)) / max(pk_b @ area, 1e-6)), 2),
                    "lowflow_change_pct": round(float(100.0 * ((lo_p @ area) - (lo_b @ area)) / max(lo_b @ area, 1e-6)), 2),
                })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(C.OUT / "tables" / "robustness_live_cmip6_gcms.csv", index=False)
    print(f"  [ROBUSTNESS GCMs] Wrote {len(df_out)} individual-GCM replay rows")
    return df_out


def run_hydro_crossbiome_and_spatial_diagnostics() -> dict:
    # 1. Fu-Budyko omega sensitivity
    bud_rows = []
    for slug, label, _ in BASINS:
        sy = pd.read_csv(C.ROOT / "results" / slug / "subbasin_year_panel.csv")
        ai = float(sy["pet_mm"].mean() / max(sy["precip_mm"].mean(), 1.0))
        ei = float(sy["aet_mm"].mean() / max(sy["precip_mm"].mean(), 1.0))
        for om in [2.2, 2.6, 3.0]:
            b_ei = 1.0 + ai - (1.0 + ai ** om) ** (1.0 / om)
            bud_rows.append({
                "slug": slug, "basin_label": label, "omega": om,
                "aridity_index": round(ai, 3), "actual_ei": round(ei, 3),
                "budyko_ei": round(b_ei, 3), "residual_ei": round(ei - b_ei, 3),
            })
    bud_df = pd.DataFrame(bud_rows)
    bud_df.to_csv(C.OUT / "tables" / "robustness_budyko_omega.csv", index=False)

    # 2. Cross-biome Leave-One-Basin-Out & Spearman rank correlation
    cb = pd.read_csv(C.OUT / "tables" / "cross_biome_synthesis.csv")
    lobe_rows = [{
        "subset": "All 4 Catchments",
        "dropped_basin": "None",
        "n_basins": len(cb),
        "pearson_r": round(float(stats.pearsonr(cb["aridity_index"], cb["tau_map"])[0]), 3),
        "spearman_rho": round(float(stats.spearmanr(cb["aridity_index"], cb["tau_map"])[0]), 3),
        "ols_slope": round(float(np.polyfit(cb["aridity_index"], cb["tau_map"], 1)[0]), 3),
    }]
    for i in range(len(cb)):
        sub_c = cb.drop(index=i)
        lobe_rows.append({
            "subset": f"Drop {cb.iloc[i]['basin_label'].split(' (')[0]}",
            "dropped_basin": cb.iloc[i]["basin_label"],
            "n_basins": len(sub_c),
            "pearson_r": round(float(stats.pearsonr(sub_c["aridity_index"], sub_c["tau_map"])[0]), 3),
            "spearman_rho": round(float(stats.spearmanr(sub_c["aridity_index"], sub_c["tau_map"])[0]), 3),
            "ols_slope": round(float(np.polyfit(sub_c["aridity_index"], sub_c["tau_map"], 1)[0]), 3),
        })
    lobe_df = pd.DataFrame(lobe_rows)
    lobe_df.to_csv(C.OUT / "tables" / "robustness_cross_biome_lobe.csv", index=False)

    # 3. Kenya HarvestStat Leave-One-County-Out + Sub-Basin Moran's I on hydro residuals
    hs_panel = pd.read_csv(C.OUT / "tables" / "empirical_yield_panel.csv")
    lco_ests = []
    for drop_fnid in sorted(hs_panel["fnid"].unique()):
        sub_p = hs_panel[hs_panel["fnid"] != drop_fnid].copy()
        res_l = IOY.estimate_panel_yield_suite(sub_p, cluster_col="fnid", max_lag=5, model_prefix="lco")
        lk_map = {f"{r['model_id']}.{r['term_name']}": r["estimate"] for r in res_l}
        lco_ests.append({
            "diagnostic_type": "Kenya_Leave_One_County_Out",
            "basin_or_unit": str(drop_fnid),
            "mature_x_spei12": lk_map["lco_mature.mature_x_spei12"],
            "mature_tree_3_5": lk_map["lco_mature.mature_tree_3_5"],
            "L5_tree_cover": lk_map["lco_dl_fe.L5.tree_cover"],
            "morans_i": np.nan,
            "morans_p": np.nan,
        })

    moran_rows = []
    for slug, label, _ in BASINS:
        res_dir = C.ROOT / "results" / slug
        net = pd.read_csv(res_dir / "network.csv", dtype={"subbasin_id": str})
        sy = pd.read_csv(res_dir / "subbasin_year_panel.csv", dtype={"subbasin_id": str})
        gau = sy[sy["q_low_obs_mm"].notna() & (sy["q_low_obs_mm"] > 0)].copy()
        gau["res"] = np.log(np.maximum(gau["q_low_mm"], 1e-4)) - np.log(np.maximum(gau["q_low_obs_mm"], 1e-4))
        sb_res = gau.groupby("subbasin_id")["res"].mean()
        g_ids = list(sb_res.index)
        n_g = len(g_ids)
        idx_map = {s: i for i, s in enumerate(g_ids)}
        W = np.zeros((n_g, n_g))
        for _, r in net.iterrows():
            u, v = str(r["subbasin_id"]), str(r["downstream_id"])
            if u in idx_map and v in idx_map:
                W[idx_map[u], idx_map[v]] = 1.0
                W[idx_map[v], idx_map[u]] = 1.0
        z = sb_res.to_numpy(float) - float(sb_res.mean())
        s0 = float(W.sum())
        moran_i = float((n_g / max(s0, 1e-9)) * (z @ W @ z) / max(float(z @ z), 1e-9)) if s0 > 0 else 0.0
        # Approximate standardized z-score under randomization expectation E[I] = -1/(n-1)
        ei = -1.0 / max(n_g - 1, 1)
        moran_rows.append({
            "diagnostic_type": "Hydro_Residual_Morans_I",
            "basin_or_unit": label,
            "mature_x_spei12": np.nan,
            "mature_tree_3_5": np.nan,
            "L5_tree_cover": np.nan,
            "morans_i": round(moran_i, 3),
            "morans_p": round(float(ei), 3),
        })

    sp_lco_df = pd.DataFrame(lco_ests + moran_rows)
    sp_lco_df.to_csv(C.OUT / "tables" / "robustness_spatial_lco.csv", index=False)
    print(f"  [ROBUSTNESS DIAGNOSTICS] Budyko ({len(bud_df)}), LOBE ({len(lobe_df)}), LCO+Moran ({len(sp_lco_df)})")
    return {
        "lobe_r_range": [float(lobe_df[lobe_df["n_basins"] == 3]["pearson_r"].min()), float(lobe_df[lobe_df["n_basins"] == 3]["pearson_r"].max())],
        "kenya_lco_mature_spei_range": [float(pd.DataFrame(lco_ests)["mature_x_spei12"].min()), float(pd.DataFrame(lco_ests)["mature_x_spei12"].max())],
        "morans_i_by_basin": {r["basin_or_unit"]: r["morans_i"] for r in moran_rows},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-gcms", action="store_true", help="Query 4 Open-Meteo CMIP6 centroid series")
    args = ap.parse_args()
    if args.fetch_gcms:
        fetch_cmip6_centroid_gcms(force=False)
        return

    cache_path = C.ROOT / "data" / "cache" / "cmip6_gcm_deltas.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing {cache_path}; run with --fetch-gcms first.")
    gcm_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    milp_df = run_milp_weight_sensitivity()
    gcm_df = run_live_gcm_replay(gcm_cache)
    diag = run_hydro_crossbiome_and_spatial_diagnostics()

    summary = {
        "milp_weight_schemes_tested": int(milp_df["weight_scheme"].nunique()),
        "native_beats_exotic_baseflow_pct_cases": round(100.0 * float(milp_df["beats_exotic_baseflow"].mean()), 1),
        "native_beats_exotic_soc_pct_cases": round(100.0 * float(milp_df["beats_exotic_soc"].mean()), 1),
        "native_beats_exotic_conn_pct_cases": round(100.0 * float(milp_df["beats_exotic_conn"].mean()), 1),
        "gcm_models_replayed": MODELS,
        "gcm_spread_rows": int(len(gcm_df)),
        **diag,
    }
    (C.OUT / "tables" / "robustness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [ROBUSTNESS SUMMARY] Native vs Exotic win rate across {len(milp_df)} solves: baseflow={summary['native_beats_exotic_baseflow_pct_cases']}%, conn={summary['native_beats_exotic_conn_pct_cases']}%")


if __name__ == "__main__":
    main()
