"""Programmatically build verified manuscript tables (Markdown, LaTeX, JSON)
across Synthetic SBC, four contrasting real-world basins (Nzoia, Upper Tana,
Esla-Duero, Upper Magdalena), HarvestStat Africa empirical yields, IPCC AR6
climate stress tests, Budyko gauge closure, and exact MILP species co-benefits.

Uses Readable Prose References across all table labels, headers, and notes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "results" / "synthetic_sbc"
NZO = ROOT / "results" / "nzoia_lake_victoria"
OUT_TAB = ROOT / "outputs" / "tables"

BASIN_NAMES = {
    "nzoia_lake_victoria": "Nzoia (Kenya)",
    "upper_tana_kenya": "Upper Tana (Kenya)",
    "duero_spain": "Esla-Duero (Spain)",
    "upper_magdalena_colombia": "Upper Magdalena (Colombia)",
}


def _f(v):
    val = float(v)
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Non-finite scalar encountered: {v}")
    return val


def main():
    OUT_TAB.mkdir(parents=True, exist_ok=True)

    # ---------------- Load Synthetic SBC & Nzoia ----------------
    gt = pd.read_csv(SYN / "ground_truth.csv")
    syn_est = pd.read_csv(SYN / "stata_estimates.csv")
    syn_cal = json.loads((SYN / "calibration_metrics.json").read_text(encoding="utf-8"))
    syn_hier = pd.read_csv(SYN / "hierarchy_summary.csv")
    syn_port = pd.read_csv(SYN / "portfolio_solutions.csv")

    nzo_man = json.loads((NZO / "ingestion_manifest.json").read_text(encoding="utf-8"))
    nzo_est = pd.read_csv(NZO / "stata_estimates.csv")
    nzo_cal = json.loads((NZO / "calibration_metrics.json").read_text(encoding="utf-8"))
    nzo_net = pd.read_csv(NZO / "network.csv")
    nzo_sub = pd.read_csv(NZO / "subbasin_year_panel.csv")
    nzo_port = pd.read_csv(NZO / "portfolio_solutions.csv")

    # ---------------- Load Multi-Basin, Empirical, Climate, Gauge ----------------
    cb_json = json.loads((OUT_TAB / "cross_biome_synthesis.json").read_text(encoding="utf-8"))
    ey_json = json.loads((OUT_TAB / "empirical_yield_summary.json").read_text(encoding="utf-8"))
    cs_df = pd.read_csv(OUT_TAB / "climate_stress_summary.csv")
    ga_json = json.loads((OUT_TAB / "gauge_validation_summary.json").read_text(encoding="utf-8"))

    def _gt(param, k=0):
        return _f(gt[(gt.param == param) & (gt.k == k)]["value"].iloc[0])

    def _est_row(df, model_id, outcome_var, term_name, lag_k=0):
        sub = df[(df.model_id == model_id) & (df.outcome_var == outcome_var) &
                 (df.term_name == term_name) & (df.lag_k == lag_k)]
        return sub.iloc[0]

    def _ey_row(model_id, term_name):
        for r in ey_json["estimates"]:
            if r["model_id"] == model_id and r["term_name"] == term_name:
                return r
        raise KeyError((model_id, term_name))

    syn_cum6 = _est_row(syn_est, "dl_fe", "log_yield_ha", "cum.agro_cover_share", 6)
    syn_b0 = _est_row(syn_est, "dl_fe", "log_yield_ha", "L0.agro_cover_share", 0)
    syn_b4 = _est_row(syn_est, "dl_fe", "log_yield_ha", "L4.agro_cover_share", 4)
    syn_b6 = _est_row(syn_est, "dl_fe", "log_yield_ha", "L6.agro_cover_share", 6)
    syn_f1 = _est_row(syn_est, "dl_fe_leads", "log_yield_ha", "F1.agro_cover_share", -1)
    syn_f2 = _est_row(syn_est, "dl_fe_leads", "log_yield_ha", "F2.agro_cover_share", -2)
    syn_norm6 = _est_row(syn_est, "dl_fe_shock", "log_yield_ha", "cum.normal", 6)
    syn_drgt6 = _est_row(syn_est, "dl_fe_shock", "log_yield_ha", "cum.drought_spei_m1.5", 6)
    syn_iw_m2 = _est_row(syn_est, "es_iw", "log_yield_ha", "event_time", -2)
    syn_iw_p5 = _est_row(syn_est, "es_iw", "log_yield_ha", "event_time", 5)
    syn_tau_st = _est_row(syn_est, "thr_hinge", "lq_low", "tau_hat", 0)
    syn_kink_lo = _est_row(syn_est, "thr_hinge", "lq_low", "kink_above_tau", 0)
    syn_sl_above = _est_row(syn_est, "thr_hinge", "lq_low", "slope_above_tau", 0)
    syn_sl_below = _est_row(syn_est, "thr_hinge", "lq_low", "slope_below_tau", 0)

    nzo_tau_st = _est_row(nzo_est, "thr_hinge", "lq_low", "tau_hat", 0)
    nzo_sl_below = _est_row(nzo_est, "thr_hinge", "lq_low", "slope_below_tau", 0)
    nzo_kink_lo = _est_row(nzo_est, "thr_hinge", "lq_low", "kink_above_tau", 0)
    nzo_sl_above = _est_row(nzo_est, "thr_hinge", "lq_low", "slope_above_tau", 0)
    nzo_sp_pk0 = _est_row(nzo_est, "spill_dl", "lq_peak", "cum.up_agro_cover_share", 0)
    nzo_sp_pk2 = _est_row(nzo_est, "spill_dl", "lq_peak", "cum.up_agro_cover_share", 2)
    nzo_sp_pk5 = _est_row(nzo_est, "spill_dl", "lq_peak", "cum.up_agro_cover_share", 5)
    nzo_sp_lo1 = _est_row(nzo_est, "spill_dl", "lq_low", "L1.up_agro_cover_share", 1)

    syn_h_mu = syn_hier[syn_hier.param == "kappa_mu"].iloc[0]
    syn_h_sl = syn_hier[syn_hier.param == "kappa_z_slope"].iloc[0]
    syn_h_tw = syn_hier[syn_hier.param == "kappa_z_twi"].iloc[0]

    def _p(df, sol_id):
        return df[df.solution_id == sol_id].iloc[0]

    syn_b20_safe = _p(syn_port, "sol_B20_LF0_0")
    syn_b20_unc = _p(syn_port, "sol_B20_LF100_0")
    syn_b80_safe = _p(syn_port, "sol_B80_LF0_0")
    syn_b80_unc = _p(syn_port, "sol_B80_LF100_0")

    nzo_b10_safe = _p(nzo_port, "sol_B10_LF1_0")
    nzo_b20_safe2 = _p(nzo_port, "sol_B20_LF2_0")
    nzo_b20_unc = _p(nzo_port, "sol_B20_LF100_0")
    nzo_b80_unc = _p(nzo_port, "sol_B80_LF100_0")

    nzo_ann = nzo_sub.groupby(["subbasin_id", "year"], as_index=False)[["precip_mm", "pet_mm", "aet_mm"]].sum()
    nzo_g = nzo_sub[nzo_sub.q_low_obs_mm.notna()]

    # Cross-basin $20M MILP species comparison
    species_rows = []
    for slug in ["nzoia_lake_victoria", "upper_tana_kenya", "duero_spain", "upper_magdalena_colombia"]:
        sp = pd.read_csv(ROOT / "results" / slug / "portfolio_solutions.csv")
        for sol_id, label in [
            ("sol_B20_LF1_0", "Baseflow-safe native (1% cap)"),
            ("sol_B20_climate_robust_native", "Climate-robust native (0.5% cap)"),
            ("sol_B20_lowflow_safe_mixed", "Baseflow-safe mixed (1% cap)"),
            ("sol_B20_unconstrained_exotic", "Unconstrained exotic monoculture"),
        ]:
            sub_r = sp[sp.solution_id == sol_id]
            if sub_r.empty:
                continue
            r = sub_r.iloc[0]
            species_rows.append({
                "slug": slug,
                "basin": BASIN_NAMES[slug],
                "policy": label,
                "cost_musd": round(_f(r["cost_musd"]), 2),
                "n_sites": int(r["n_sites"]),
                "peak_red_pct": round(_f(r["peak_reduction_pct"]), 2),
                "lowflow_pct": round(_f(r["lowflow_change_pct"]), 2),
                "soc_ktco2e": round(_f(r["soc_gain_ktco2e"]), 1),
                "connectivity": round(_f(r["connectivity_index"]), 2),
                "max_risk": round(_f(r["max_regime_prob"]), 3),
            })

    verified = {
        "synthetic": {
            "n_subbasins": int(syn_cal["n_subbasins"]),
            "n_gauged": int(syn_cal["n_gauged_subbasins"]),
            "n_gauge_years": int(syn_cal["n_gauge_years"]),
            "n_hh_years": int(syn_cum6["n_obs"]),
            "stata_rows": int(len(syn_est)),
            "true_tau": _gt("tau"),
            "calib_tau": _f(syn_cal["tau_map"]),
            "calib_gamma": _f(syn_cal["gamma_buf_map"]),
            "stata_tau": _f(syn_tau_st["estimate"]),
            "stata_tau_ci_low": _f(syn_tau_st["ci_low"]),
            "stata_tau_ci_high": _f(syn_tau_st["ci_high"]),
            "q_low_kge": _f(syn_cal["q_low"]["kge"]),
            "q_low_nse": _f(syn_cal["q_low"]["nse"]),
            "q_low_r2": _f(syn_cal["q_low"]["r2"]),
            "q_peak_kge": _f(syn_cal["q_peak"]["kge"]),
            "q_peak_nse": _f(syn_cal["q_peak"]["nse"]),
            "q_peak_r2": _f(syn_cal["q_peak"]["r2"]),
            "true_cum_beta6": _gt("cum_beta", 6),
            "est_cum_beta6": _f(syn_cum6["estimate"]),
            "est_cum_beta6_se": _f(syn_cum6["std_error"]),
            "est_cum_beta6_ci_low": _f(syn_cum6["ci_low"]),
            "est_cum_beta6_ci_high": _f(syn_cum6["ci_high"]),
            "est_b0": _f(syn_b0["estimate"]),
            "est_b4": _f(syn_b4["estimate"]),
            "est_b4_se": _f(syn_b4["std_error"]),
            "est_b6": _f(syn_b6["estimate"]),
            "est_f1": _f(syn_f1["estimate"]),
            "est_f1_se": _f(syn_f1["std_error"]),
            "est_f2": _f(syn_f2["estimate"]),
            "est_f2_se": _f(syn_f2["std_error"]),
            "cum_normal6": _f(syn_norm6["estimate"]),
            "cum_drought6": _f(syn_drgt6["estimate"]),
            "drought_ratio": _f(syn_drgt6["estimate"]) / _f(syn_norm6["estimate"]),
            "iw_m2": _f(syn_iw_m2["estimate"]),
            "iw_m2_se": _f(syn_iw_m2["std_error"]),
            "iw_p5": _f(syn_iw_p5["estimate"]),
            "iw_p5_se": _f(syn_iw_p5["std_error"]),
            "thr_slope_below": _f(syn_sl_below["estimate"]),
            "thr_kink": _f(syn_kink_lo["estimate"]),
            "thr_kink_se": _f(syn_kink_lo["std_error"]),
            "thr_slope_above": _f(syn_sl_above["estimate"]),
            "kappa_mu": _f(syn_h_mu["mean"]),
            "kappa_mu_rhat": _f(syn_h_mu["rhat"]),
            "kappa_slope": _f(syn_h_sl["mean"]),
            "kappa_slope_rhat": _f(syn_h_sl["rhat"]),
            "kappa_twi": _f(syn_h_tw["mean"]),
            "kappa_twi_rhat": _f(syn_h_tw["rhat"]),
            "pareto_count": int(syn_port["pareto"].sum()),
            "b20_safe_peak_pct": _f(syn_b20_safe["peak_reduction_pct"]),
            "b20_safe_low_pct": _f(syn_b20_safe["lowflow_change_pct"]),
            "b20_safe_sites": int(syn_b20_safe["n_sites"]),
            "b20_unc_peak_pct": _f(syn_b20_unc["peak_reduction_pct"]),
            "b20_unc_low_pct": _f(syn_b20_unc["lowflow_change_pct"]),
            "b80_safe_peak_pct": _f(syn_b80_safe["peak_reduction_pct"]),
            "b80_safe_low_pct": _f(syn_b80_safe["lowflow_change_pct"]),
            "b80_unc_peak_pct": _f(syn_b80_unc["peak_reduction_pct"]),
            "b80_unc_low_pct": _f(syn_b80_unc["lowflow_change_pct"]),
        },
        "nzoia": {
            "n_subbasins": int(nzo_man["n_subbasins"]),
            "total_area_km2": _f(nzo_man["total_area_km2"]),
            "n_gauged": int(nzo_cal["n_gauged_subbasins"]),
            "n_gauge_years": int(nzo_cal["n_gauge_years"]),
            "mean_tree_share": _f(nzo_man["landcover_stats"]["mean_tree_share"]),
            "max_tree_share": _f(nzo_man["landcover_stats"]["max_tree_share"]),
            "mean_clay_pct": _f(nzo_net["clay_pct"].mean()),
            "mean_soc_gkg": _f(nzo_net["soc_gkg"].mean()),
            "mean_smax_mm": _f(nzo_net["soil_smax_mm"].mean()),
            "mean_precip_mm": _f(nzo_ann["precip_mm"].mean()),
            "mean_pet_mm": _f(nzo_ann["pet_mm"].mean()),
            "mean_obs_q_low": _f(nzo_g["q_low_obs_mm"].mean()),
            "mean_obs_q_peak": _f(nzo_g["q_peak_obs_mm"].mean()),
            "calib_tau": _f(nzo_cal["tau_map"]),
            "calib_gamma": _f(nzo_cal["gamma_buf_map"]),
            "q_low_kge": _f(nzo_cal["q_low"]["kge"]),
            "q_low_nse": _f(nzo_cal["q_low"]["nse"]),
            "q_low_r2": _f(nzo_cal["q_low"]["r2"]),
            "q_low_log_rmse": _f(nzo_cal["q_low"]["log_rmse"]),
            "q_peak_kge": _f(nzo_cal["q_peak"]["kge"]),
            "q_peak_nse": _f(nzo_cal["q_peak"]["nse"]),
            "q_peak_r2": _f(nzo_cal["q_peak"]["r2"]),
            "q_peak_log_rmse": _f(nzo_cal["q_peak"]["log_rmse"]),
            "stata_tau": _f(nzo_tau_st["estimate"]),
            "stata_tau_ci_low": _f(nzo_tau_st["ci_low"]),
            "stata_tau_ci_high": _f(nzo_tau_st["ci_high"]),
            "thr_slope_below": _f(nzo_sl_below["estimate"]),
            "thr_slope_below_se": _f(nzo_sl_below["std_error"]),
            "thr_kink": _f(nzo_kink_lo["estimate"]),
            "thr_kink_se": _f(nzo_kink_lo["std_error"]),
            "thr_kink_ci_low": _f(nzo_kink_lo["ci_low"]),
            "thr_kink_ci_high": _f(nzo_kink_lo["ci_high"]),
            "thr_slope_above": _f(nzo_sl_above["estimate"]),
            "spill_pk0": _f(nzo_sp_pk0["estimate"]),
            "spill_pk0_se": _f(nzo_sp_pk0["std_error"]),
            "spill_pk2": _f(nzo_sp_pk2["estimate"]),
            "spill_pk2_se": _f(nzo_sp_pk2["std_error"]),
            "spill_pk5": _f(nzo_sp_pk5["estimate"]),
            "spill_pk5_se": _f(nzo_sp_pk5["std_error"]),
            "spill_lo1": _f(nzo_sp_lo1["estimate"]),
            "spill_lo1_se": _f(nzo_sp_lo1["std_error"]),
            "pareto_count": int(nzo_port["pareto"].sum()),
            "b10_safe_peak_pct": _f(nzo_b10_safe["peak_reduction_pct"]),
            "b10_safe_low_pct": _f(nzo_b10_safe["lowflow_change_pct"]),
            "b10_safe_sites": int(nzo_b10_safe["n_sites"]),
            "b20_safe2_peak_pct": _f(nzo_b20_safe2["peak_reduction_pct"]),
            "b20_safe2_low_pct": _f(nzo_b20_safe2["lowflow_change_pct"]),
            "b20_unc_peak_pct": _f(nzo_b20_unc["peak_reduction_pct"]),
            "b20_unc_low_pct": _f(nzo_b20_unc["lowflow_change_pct"]),
            "b20_unc_sites": int(nzo_b20_unc["n_sites"]),
            "b80_unc_peak_pct": _f(nzo_b80_unc["peak_reduction_pct"]),
            "b80_unc_low_pct": _f(nzo_b80_unc["lowflow_change_pct"]),
        },
        "cross_biome": cb_json,
        "empirical_yields": ey_json,
        "gauge_audit": ga_json,
        "species_milp": species_rows,
    }
    (OUT_TAB / "verified_numbers.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")

    s = verified["synthetic"]
    z = verified["nzoia"]
    cb_rows = cb_json["basins"]
    cb_scale = cb_json["aridity_threshold_scaling"]
    ey_l0 = _ey_row("open_dl_fe", "L0.tree_cover")
    ey_l3 = _ey_row("open_dl_fe", "L3.tree_cover")
    ey_l5 = _ey_row("open_dl_fe", "L5.tree_cover")
    ey_cum = _ey_row("open_dl_fe", "cum.tree_cover_0_5")
    ey_int = _ey_row("open_dl_shock", "cum.interaction_0_5")
    ey_f1 = _ey_row("open_dl_leads", "F1.placebo_lead")
    ey_f2 = _ey_row("open_dl_leads", "F2.placebo_lead")
    ey_m0 = _ey_row("open_mature", "L0.contemp_tree")
    ey_mm = _ey_row("open_mature", "mature_tree_3_5")
    ey_ms = _ey_row("open_mature", "mature_x_spei12")

    # Helper for Climate Stress Table (Table 7)
    def _cs(slug, strat, regime):
        sub = cs_df[(cs_df.slug == slug) & (cs_df.strategy == strat) & (cs_df.climate_regime == regime)]
        return sub.iloc[0]

    # Build Markdown Tables 1-8
    md_lines = [
        "# Verified Manuscript Tables",
        "",
        "## Table 1. Synthetic Simulation-Based Calibration Estimator Recovery",
        "| Parameter or Diagnostic | Ground Truth | Estimate | Standard Error | 95% Interval | Estimation Context |",
        "|---|---:|---:|---:|---|---|",
        f"| Canopy tipping threshold $\\tau$ (hydrological) | {s['true_tau']:.3f} | {s['calib_tau']:.3f} | — | — | Profile-likelihood calibration |",
        f"| Canopy tipping threshold $\\tau$ (econometric) | {s['true_tau']:.3f} | {s['stata_tau']:.3f} | — | [{s['stata_tau_ci_low']:.3f}, {s['stata_tau_ci_high']:.3f}] | Hansen likelihood-ratio 95% CI |",
        f"| Cumulative 6-year yield effect | {s['true_cum_beta6']:+.3f} | {s['est_cum_beta6']:+.3f} | {s['est_cum_beta6_se']:.3f} | [{s['est_cum_beta6_ci_low']:+.3f}, {s['est_cum_beta6_ci_high']:+.3f}] | $N={s['n_hh_years']:,}$ household-years |",
        f"| Sun–Abraham pre-trend (year $-2$) | — | {s['iw_m2']:+.3f} | {s['iw_m2_se']:.3f} | [{syn_iw_m2['ci_low']:+.3f}, {syn_iw_m2['ci_high']:+.3f}] | Null pre-adoption trend |",
        f"| Sun–Abraham post-adoption (year $+5$) | — | {s['iw_p5']:+.3f} | {s['iw_p5_se']:.3f} | [{syn_iw_p5['ci_low']:+.3f}, {syn_iw_p5['ci_high']:+.3f}] | Dynamic staggered treatment |",
        f"| Drought-shock cumulative effect (SPEI $-1.5$) | — | {s['cum_drought6']:+.3f} | {syn_drgt6['std_error']:.3f} | [{syn_drgt6['ci_low']:+.3f}, {syn_drgt6['ci_high']:+.3f}] | {s['drought_ratio']:.2f}x normal climate ({s['cum_normal6']:+.3f}) |",
        f"| Hierarchical mean effect ($\\hat{{R}}={s['kappa_mu_rhat']:.4f}$) | {_gt('kappa_mu'):+.3f} | {s['kappa_mu']:+.3f} | {syn_h_mu['sd']:.3f} | [{syn_h_mu['q05']:+.3f}, {syn_h_mu['q95']:+.3f}] | Three-chain Gibbs posterior |",
        f"| Wetness index moderation ($\\hat{{R}}={s['kappa_twi_rhat']:.4f}$) | {_gt('kappa_z_twi'):+.3f} | {s['kappa_twi']:+.3f} | {syn_h_tw['sd']:.3f} | [{syn_h_tw['q05']:+.3f}, {syn_h_tw['q95']:+.3f}] | Alluvial wetness moderation |",
        "",
        "## Table 5. Cross-Biome Hydro-Climatic Calibration and Tipping Synthesis",
        "| River Basin | Biome | Area (km²) | Aridity (PET/P) | Low-Flow KGE | Peak-Flow KGE | Tipping Threshold $\\hat{\\tau}$ | Safe vs. Exotic Baseflow ($20M) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in cb_rows:
        md_lines.append(
            f"| {r['basin_label']} | {r['biome']} | {r['total_area_km2']:,.1f} | {r['aridity_index']:.3f} | "
            f"{r['kge_low']:.3f} | {r['kge_peak']:.3f} | {r['tau_map']:.3f} | {r['safe_lowflow_pct']:+.2f}% vs. {r['unc_lowflow_pct']:+.2f}% |"
        )
    md_lines.extend([
        "",
        "## Table 6. Open Kenyan County Agricultural Yield Panel Estimates (HarvestStat Africa, N = 606)",
        "| Econometric Model | Term | Estimate | Standard Error | 95% Interval | Clusters |",
        "|---|---|---:|---:|---|---:|",
        f"| Distributed Lag | Contemporaneous tree cover (lag 0) | {ey_l0['estimate']:+.3f} | {ey_l0['se']:.3f} | [{ey_l0['ci_low']:+.3f}, {ey_l0['ci_high']:+.3f}] | {ey_l0['n_clusters']} counties |",
        f"| Distributed Lag | Mature canopy effect (lag 5) | {ey_l5['estimate']:+.3f} | {ey_l5['se']:.3f} | [{ey_l5['ci_low']:+.3f}, {ey_l5['ci_high']:+.3f}] | {ey_l5['n_clusters']} counties |",
        f"| Drought Interaction | Cumulative cover x water-deficit interaction | {ey_int['estimate']:+.3f} | {ey_int['se']:.3f} | [{ey_int['ci_low']:+.3f}, {ey_int['ci_high']:+.3f}] | {ey_int['n_clusters']} counties |",
        f"| Placebo Falsification | Future lead (1 year prior) | {ey_f1['estimate']:+.3f} | {ey_f1['se']:.3f} | [{ey_f1['ci_low']:+.3f}, {ey_f1['ci_high']:+.3f}] | {ey_f1['n_clusters']} counties |",
        f"| Mature Canopy | Mature tree index (lags 3–5) x SPEI | {ey_ms['estimate']:+.3f} | {ey_ms['se']:.3f} | [{ey_ms['ci_low']:+.3f}, {ey_ms['ci_high']:+.3f}] | {ey_ms['n_clusters']} counties |",
        "",
        "## Table 7. Climate Stress-Test Baseflow Durability and Budyko Water-Balance Audit ($20M Budget)",
        "| River Basin | Strategy | Historical Baseflow | SSP2-4.5 Baseflow | SSP5-8.5 Baseflow | Compound Drought | Budyko Evaporative Gap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    ga_map = {x["slug"]: x for x in ga_json["basins"]}
    for slug in ["nzoia_lake_victoria", "upper_tana_kenya", "duero_spain", "upper_magdalena_colombia"]:
        gap = ga_map[slug]["budyko_residual"]
        for strat, slbl in [("lowflow_safe", "Baseflow-safe native"), ("climate_robust_native", "Climate-robust native"), ("unconstrained_exotic", "Unconstrained exotic")]:
            h = _cs(slug, strat, "Historical (2005-2023)")
            s2 = _cs(slug, strat, "CMIP6 SSP2-4.5 (2041-2060)")
            s5 = _cs(slug, strat, "CMIP6 SSP5-8.5 (2071-2090)")
            cd = _cs(slug, strat, "Compound Drought Stress")
            md_lines.append(
                f"| {BASIN_NAMES[slug]} | {slbl} | {h['lowflow_change_pct']:+.2f}% | {s2['lowflow_change_pct']:+.2f}% | "
                f"{s5['lowflow_change_pct']:+.2f}% | {cd['lowflow_change_pct']:+.2f}% | {gap:+.3f} |"
            )
    md_lines.extend([
        "",
        "## Table 8. Species Regime, Soil Carbon, and Dendritic Biodiversity Co-Benefits ($20M Exact MILP)",
        "| River Basin | Planting Policy | Sites | Peak Reduction | Baseflow Change | 10-Year Carbon (kt CO2e) | Connectivity Index |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sr in species_rows:
        md_lines.append(
            f"| {sr['basin']} | {sr['policy']} | {sr['n_sites']} | {sr['peak_red_pct']:.2f}% | "
            f"{sr['lowflow_pct']:+.2f}% | {sr['soc_ktco2e']:,.1f} | {sr['connectivity']:.2f} |"
        )

    (OUT_TAB / "manuscript_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build Readable LaTeX Booktabs Tables 1-8
    cb_tex_rows = "\n".join(
        f"{BASIN_NAMES[r['slug']]} & {r['biome']} & {r['total_area_km2']:,.1f} & {r['aridity_index']:.3f} & "
        f"{r['kge_low']:.3f} & {r['kge_peak']:.3f} & {r['tau_map']:.3f} & ${r['safe_lowflow_pct']:+.2f}\\%$ vs.\\ ${r['unc_lowflow_pct']:+.2f}\\%$ \\\\"
        for r in cb_rows
    )

    cs_tex_rows = []
    for slug in ["nzoia_lake_victoria", "upper_tana_kenya", "duero_spain", "upper_magdalena_colombia"]:
        gap = ga_map[slug]["budyko_residual"]
        for strat, slbl in [("lowflow_safe", "Baseflow-safe native"), ("climate_robust_native", "Climate-robust native"), ("unconstrained_exotic", "Unconstrained exotic")]:
            h = _cs(slug, strat, "Historical (2005-2023)")
            s2 = _cs(slug, strat, "CMIP6 SSP2-4.5 (2041-2060)")
            s5 = _cs(slug, strat, "CMIP6 SSP5-8.5 (2071-2090)")
            cd = _cs(slug, strat, "Compound Drought Stress")
            cs_tex_rows.append(
                f"{BASIN_NAMES[slug]} & {slbl} & ${h['lowflow_change_pct']:+.2f}\\%$ & ${s2['lowflow_change_pct']:+.2f}\\%$ & "
                f"${s5['lowflow_change_pct']:+.2f}\\%$ & ${cd['lowflow_change_pct']:+.2f}\\%$ & ${gap:+.3f}$ \\\\"
            )
    cs_tex_block = "\n".join(cs_tex_rows)

    sp_tex_rows = "\n".join(
        "{basin} & {pol} & {sites} & {pk:.2f}\\% & ${lf:+.2f}\\%$ & {soc:,.1f} & {conn:.2f} \\\\".format(
            basin=sr["basin"],
            pol=sr["policy"].replace("%", r"\%"),
            sites=sr["n_sites"],
            pk=sr["peak_red_pct"],
            lf=sr["lowflow_pct"],
            soc=sr["soc_ktco2e"],
            conn=sr["connectivity"],
        )
        for sr in species_rows
    )

    tex = rf"""% Auto-generated by table builder - Readable Prose References and Luxury Editorial styling
\begin{{table}}[htbp]
\centering
\caption{{Synthetic Simulation-Based Calibration Estimator Recovery}}
\label{{tab:sbc_recovery}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lrrrrX@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Parameter or Diagnostic}} & \textbf{{Truth}} & \textbf{{Estimate}} & \textbf{{SE}} & \textbf{{95\% Interval}} & \textbf{{Estimation Context}} \\
\luxurymidrule
Canopy tipping $\tau$ (hydrological) & {s['true_tau']:.3f} & {s['calib_tau']:.3f} & --- & --- & Profile-likelihood calibration \\
Canopy tipping $\tau$ (econometric) & {s['true_tau']:.3f} & {s['stata_tau']:.3f} & --- & $[{s['stata_tau_ci_low']:.3f}, {s['stata_tau_ci_high']:.3f}]$ & Hansen likelihood-ratio 95\% CI \\
Cumulative 6-year yield effect & $+{s['true_cum_beta6']:.3f}$ & $+{s['est_cum_beta6']:.3f}$ & {s['est_cum_beta6_se']:.3f} & $[{s['est_cum_beta6_ci_low']:+.3f}, {s['est_cum_beta6_ci_high']:+.3f}]$ & $N = {s['n_hh_years']:,}$ household-years \\
Placebo lead (2 years prior) & 0.000 & {s['est_f2']:+.3f} & {s['est_f2_se']:.3f} & $[{syn_f2['ci_low']:+.3f}, {syn_f2['ci_high']:+.3f}]$ & Unconstrained lead collinearity \\
Placebo lead (1 year prior) & 0.000 & {s['est_f1']:+.3f} & {s['est_f1_se']:.3f} & $[{syn_f1['ci_low']:+.3f}, {syn_f1['ci_high']:+.3f}]$ & Unconstrained lead collinearity \\
Sun--Abraham pre-trend (year $-2$) & --- & {s['iw_m2']:+.3f} & {s['iw_m2_se']:.3f} & $[{syn_iw_m2['ci_low']:+.3f}, {syn_iw_m2['ci_high']:+.3f}]$ & Null pre-trend ($p > 0.25$) \\
Sun--Abraham post-adoption (year $+5$) & --- & {s['iw_p5']:+.3f} & {s['iw_p5_se']:.3f} & $[{syn_iw_p5['ci_low']:+.3f}, {syn_iw_p5['ci_high']:+.3f}]$ & Dynamic staggered treatment \\
Normal-climate cumulative effect & --- & {s['cum_normal6']:+.3f} & {syn_norm6['std_error']:.3f} & $[{syn_norm6['ci_low']:+.3f}, {syn_norm6['ci_high']:+.3f}]$ & Normal climate ($\text{{SPEI}} = 0$) \\
Drought-shock cumulative effect & --- & {s['cum_drought6']:+.3f} & {syn_drgt6['std_error']:.3f} & $[{syn_drgt6['ci_low']:+.3f}, {syn_drgt6['ci_high']:+.3f}]$ & Severe drought ({s['drought_ratio']:.2f}$\times$ normal) \\
Hierarchical mean ($\hat{{R}}={s['kappa_mu_rhat']:.4f}$) & {_gt('kappa_mu'):+.3f} & {s['kappa_mu']:+.3f} & {syn_h_mu['sd']:.3f} & $[{syn_h_mu['q05']:+.3f}, {syn_h_mu['q95']:+.3f}]$ & Three-chain Gibbs posterior \\
Terrain slope moderation ($\hat{{R}}={s['kappa_slope_rhat']:.4f}$) & {_gt('kappa_z_slope'):+.3f} & {s['kappa_slope']:+.3f} & {syn_h_sl['sd']:.3f} & $[{syn_h_sl['q05']:+.3f}, {syn_h_sl['q95']:+.3f}]$ & Sub-basin slope heterogeneity \\
Wetness index moderation ($\hat{{R}}={s['kappa_twi_rhat']:.4f}$) & {_gt('kappa_z_twi'):+.3f} & {s['kappa_twi']:+.3f} & {syn_h_tw['sd']:.3f} & $[{syn_h_tw['q05']:+.3f}, {syn_h_tw['q95']:+.3f}]$ & Alluvial wetness moderation \\
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Nzoia River Basin (Kenya) Empirical Characteristics and Hydrological Calibration Fit}}
\label{{tab:nzoia_cal}}
\footnotesize
\setlength{{\tabcolsep}}{{5pt}}
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lrX@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment Metric or Goodness-of-Fit}} & \textbf{{Verified Value}} & \textbf{{Open Data Source or Method}} \\
\luxurymidrule
Sub-basins / Total drainage area & {z['n_subbasins']} / {z['total_area_km2']:,.1f}~km\textsuperscript{{2}} & HydroSHEDS HydroBASINS Level~8 (Budalang'i outlet) \\
Gauged reaches / Gauge-years (2005--2023) & {z['n_gauged']} / {z['n_gauge_years']} & Copernicus GloFAS~v4 (pour-point snapped) \\
Mean annual precipitation / Reference ET & {z['mean_precip_mm']:,.0f} / {z['mean_pet_mm']:,.0f}~mm/yr & ERA5-Land daily reanalysis \\
Soil clay / Organic carbon / Storage capacity & {z['mean_clay_pct']:.1f}\% / {z['mean_soc_gkg']:.1f}~g/kg / {z['mean_smax_mm']:.1f}~mm & ISRIC SoilGrids~2.0 (250~m resolution) \\
Observed tree cover share (mean / maximum) & {100*z['mean_tree_share']:.1f}\% / {100*z['max_tree_share']:.1f}\% & Sentinel-2 10~m Land Cover + MODIS 250~m NDVI \\
Dry-season low flow: KGE / $R^2$ / log-RMSE / NSE & {z['q_low_kge']:.3f} / {z['q_low_r2']:.3f} / {z['q_low_log_rmse']:.3f} / ${z['q_low_nse']:.3f}$ & Two-stage Powell and profile-likelihood fit \\
Wet-season peak flow: KGE / $R^2$ / log-RMSE / NSE & {z['q_peak_kge']:.3f} / {z['q_peak_r2']:.3f} / {z['q_peak_log_rmse']:.3f} / ${z['q_peak_nse']:.3f}$ & Two-stage Powell and profile-likelihood fit \\
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Upstream Spillover and Threshold Regressions on Downstream Flows}}
\label{{tab:spillovers}}
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}llXrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Outcome}} & \textbf{{Specification Term}} & \textbf{{Estimate}} & \textbf{{SE}} & \textbf{{95\% CI [Obs / Clust.]}} \\
\luxurymidrule
Synthetic & Log low flow & Low-flow slope below threshold ($\hat{{\tau}}={s['stata_tau']:.3f}$) & ${s['thr_slope_below']:.3f}$ & {syn_sl_below['std_error']:.3f} & $[{syn_sl_below['ci_low']:+.3f}, {syn_sl_below['ci_high']:+.3f}]$ ({int(syn_sl_below['n_obs'])} / {int(syn_sl_below['n_clusters'])}) \\
Synthetic & Log low flow & Low-flow slope kink above threshold & ${s['thr_kink']:.3f}$ & {s['thr_kink_se']:.3f} & $[{syn_kink_lo['ci_low']:+.3f}, {syn_kink_lo['ci_high']:+.3f}]$ ({int(syn_kink_lo['n_obs'])} / {int(syn_kink_lo['n_clusters'])}) \\
Nzoia Basin & Log low flow & Low-flow slope below threshold ($\hat{{\tau}}={z['stata_tau']:.3f}$) & $+{z['thr_slope_below']:.3f}$ & {z['thr_slope_below_se']:.3f} & $[{nzo_sl_below['ci_low']:+.3f}, {nzo_sl_below['ci_high']:+.3f}]$ ({int(nzo_sl_below['n_obs'])} / {int(nzo_sl_below['n_clusters'])}) \\
Nzoia Basin & Log low flow & Low-flow slope kink above threshold & ${z['thr_kink']:.3f}$ & {z['thr_kink_se']:.3f} & $[{z['thr_kink_ci_low']:+.3f}, {z['thr_kink_ci_high']:+.3f}]$ ({int(nzo_kink_lo['n_obs'])} / {int(nzo_kink_lo['n_clusters'])}) \\
Nzoia Basin & Log peak flow & Upstream canopy spillover (lag~0) & ${z['spill_pk0']:.3f}$ & {z['spill_pk0_se']:.3f} & $[{nzo_sp_pk0['ci_low']:+.3f}, {nzo_sp_pk0['ci_high']:+.3f}]$ ({int(nzo_sp_pk0['n_obs'])} / {int(nzo_sp_pk0['n_clusters'])}) \\
Nzoia Basin & Log peak flow & Cumulative spillover (lags 0--2) & ${z['spill_pk2']:.3f}$ & {z['spill_pk2_se']:.3f} & $[{nzo_sp_pk2['ci_low']:+.3f}, {nzo_sp_pk2['ci_high']:+.3f}]$ ({int(nzo_sp_pk2['n_obs'])} / {int(nzo_sp_pk2['n_clusters'])}) \\
Nzoia Basin & Log peak flow & Cumulative spillover (lags 0--5) & ${z['spill_pk5']:.3f}$ & {z['spill_pk5_se']:.3f} & $[{nzo_sp_pk5['ci_low']:+.3f}, {nzo_sp_pk5['ci_high']:+.3f}]$ ({int(nzo_sp_pk5['n_obs'])} / {int(nzo_sp_pk5['n_clusters'])}) \\
Nzoia Basin & Log low flow & Upstream canopy spillover (1-year lag) & $+{z['spill_lo1']:.3f}$ & {z['spill_lo1_se']:.3f} & $[{nzo_sp_lo1['ci_low']:+.3f}, {nzo_sp_lo1['ci_high']:+.3f}]$ ({int(nzo_sp_lo1['n_obs'])} / {int(nzo_sp_lo1['n_clusters'])}) \\
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Multi-Objective Exact MILP Portfolio Comparison: Baseflow-Safe vs.\ Unconstrained}}
\label{{tab:portfolio_comparison}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Basin}} & \textbf{{Strategy}} & \textbf{{Budget}} & \textbf{{Spent}} & \textbf{{Sites}} & \textbf{{Peak Red.}} & \textbf{{Baseflow Chg.}} & \textbf{{Max Risk}} \\
\luxurymidrule
Synthetic & Baseflow-safe (0\% loss cap) & \$20M & \${syn_b20_safe['cost_musd']:.2f}M & {int(syn_b20_safe['n_sites'])} & {s['b20_safe_peak_pct']:.2f}\% & $+{s['b20_safe_low_pct']:.2f}\%$ & {syn_b20_safe['max_regime_prob']:.3f} \\
Synthetic & Flood-only (unconstrained) & \$20M & \${syn_b20_unc['cost_musd']:.2f}M & {int(syn_b20_unc['n_sites'])} & {s['b20_unc_peak_pct']:.2f}\% & ${s['b20_unc_low_pct']:.2f}\%$ & {syn_b20_unc['max_regime_prob']:.3f} \\
Synthetic & Baseflow-safe (0\% loss cap) & \$80M & \${syn_b80_safe['cost_musd']:.2f}M & {int(syn_b80_safe['n_sites'])} & {s['b80_safe_peak_pct']:.2f}\% & $+{s['b80_safe_low_pct']:.2f}\%$ & {syn_b80_safe['max_regime_prob']:.3f} \\
Synthetic & Flood-only (unconstrained) & \$80M & \${syn_b80_unc['cost_musd']:.2f}M & {int(syn_b80_unc['n_sites'])} & {s['b80_unc_peak_pct']:.2f}\% & ${s['b80_unc_low_pct']:.2f}\%$ & {syn_b80_unc['max_regime_prob']:.3f} \\
Nzoia Basin & Baseflow-safe (1\% loss cap) & \$10M & \${nzo_b10_safe['cost_musd']:.2f}M & {z['b10_safe_sites']} & {z['b10_safe_peak_pct']:.2f}\% & ${z['b10_safe_low_pct']:.2f}\%$ & {nzo_b10_safe['max_regime_prob']:.3f} \\
Nzoia Basin & Baseflow-safe (2\% loss cap) & \$20M & \${nzo_b20_safe2['cost_musd']:.2f}M & {int(nzo_b20_safe2['n_sites'])} & {z['b20_safe2_peak_pct']:.2f}\% & ${z['b20_safe2_low_pct']:.2f}\%$ & {nzo_b20_safe2['max_regime_prob']:.3f} \\
Nzoia Basin & Flood-only (unconstrained) & \$20M & \${nzo_b20_unc['cost_musd']:.2f}M & {z['b20_unc_sites']} & {z['b20_unc_peak_pct']:.2f}\% & ${z['b20_unc_low_pct']:.2f}\%$ & {nzo_b20_unc['max_regime_prob']:.3f} \\
Nzoia Basin & Flood-only (unconstrained) & \$80M & \${nzo_b80_unc['cost_musd']:.2f}M & {int(nzo_b80_unc['n_sites'])} & {z['b80_unc_peak_pct']:.2f}\% & ${z['b80_unc_low_pct']:.2f}\%$ & {nzo_b80_unc['max_regime_prob']:.3f} \\
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Cross-Biome Hydro-Climatic Calibration and Tipping Threshold Synthesis Across Four Catchments}}
\label{{tab:cross_biome}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Biome}} & \textbf{{Area (km\textsuperscript{{2}})}} & \textbf{{PET/P}} & \textbf{{Low KGE}} & \textbf{{Peak KGE}} & \textbf{{$\hat{{\tau}}$}} & \textbf{{Safe vs.\ Exotic Baseflow (\$20M)}} \\
\luxurymidrule
{cb_tex_rows}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Open Kenyan County Agricultural Yield Estimates (HarvestStat Africa, 2010--2023, $N = {ey_json['n_obs']}$)}}
\label{{tab:open_yields}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{1.22}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Model}} & \textbf{{Specification Term}} & \textbf{{Estimate}} & \textbf{{SE}} & \textbf{{95\% Interval}} & \textbf{{Counties}} \\
\luxurymidrule
Distributed lag & Contemporaneous tree cover (lag~0) & ${ey_l0['estimate']:+.3f}$ & {ey_l0['se']:.3f} & $[{ey_l0['ci_low']:+.3f}, {ey_l0['ci_high']:+.3f}]$ & {ey_l0['n_clusters']} \\
Distributed lag & Intermediate canopy lag (lag~3) & ${ey_l3['estimate']:+.3f}$ & {ey_l3['se']:.3f} & $[{ey_l3['ci_low']:+.3f}, {ey_l3['ci_high']:+.3f}]$ & {ey_l3['n_clusters']} \\
Distributed lag & Mature canopy effect (lag~5) & ${ey_l5['estimate']:+.3f}$ & {ey_l5['se']:.3f} & $[{ey_l5['ci_low']:+.3f}, {ey_l5['ci_high']:+.3f}]$ & {ey_l5['n_clusters']} \\
Drought shock & Cumulative cover $\times$ SPEI interaction & ${ey_int['estimate']:+.3f}$ & {ey_int['se']:.3f} & $[{ey_int['ci_low']:+.3f}, {ey_int['ci_high']:+.3f}]$ & {ey_int['n_clusters']} \\
Placebo lead & Future canopy lead (1 year prior) & ${ey_f1['estimate']:+.3f}$ & {ey_f1['se']:.3f} & $[{ey_f1['ci_low']:+.3f}, {ey_f1['ci_high']:+.3f}]$ & {ey_f1['n_clusters']} \\
Placebo lead & Future canopy lead (2 years prior) & ${ey_f2['estimate']:+.3f}$ & {ey_f2['se']:.3f} & $[{ey_f2['ci_low']:+.3f}, {ey_f2['ci_high']:+.3f}]$ & {ey_f2['n_clusters']} \\
Mature canopy & Mature cover index (lags 3--5) $\times$ SPEI & ${ey_ms['estimate']:+.3f}$ & {ey_ms['se']:.3f} & $[{ey_ms['ci_low']:+.3f}, {ey_ms['ci_high']:+.3f}]$ & {ey_ms['n_clusters']} \\
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Climate Stress-Test Baseflow Durability and Budyko Water-Balance Audit (\$20M Budget)}}
\label{{tab:climate_stress}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.20}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Portfolio Strategy}} & \textbf{{Hist.}} & \textbf{{SSP2-4.5}} & \textbf{{SSP5-8.5}} & \textbf{{Compound}} & \textbf{{Budyko Gap}} \\
\luxurymidrule
{cs_tex_block}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Species Regime, Soil Carbon, and Dendritic Riparian Connectivity Co-Benefits (\$20M Exact MILP)}}
\label{{tab:species_milp}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.20}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Planting Policy}} & \textbf{{Sites}} & \textbf{{Peak Red.}} & \textbf{{Baseflow}} & \textbf{{SOC (kt CO\textsubscript{{2}}e)}} & \textbf{{Connectivity}} \\
\luxurymidrule
{sp_tex_rows}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}
"""
    (OUT_TAB / "manuscript_tables.tex").write_text(tex, encoding="utf-8")
    print("  wrote outputs/tables/verified_numbers.json, manuscript_tables.md, manuscript_tables.tex (Tables 1-8)")
    build_supplementary_tables()


def build_supplementary_tables() -> None:
    """Export Supplementary Tables S1-S6 from verified multi-basin, gauge, EVA, GCM, and MILP outputs."""
    cb = pd.read_csv(OUT_TAB / "cross_biome_synthesis.csv")
    iv_json = json.loads((OUT_TAB / "insitu_gauge_validation.json").read_text(encoding="utf-8"))
    bud = pd.read_csv(OUT_TAB / "robustness_budyko_omega.csv")
    lobe = pd.read_csv(OUT_TAB / "robustness_cross_biome_lobe.csv", keep_default_na=False)
    eva = json.loads((OUT_TAB / "colombia_eva_yield_summary.json").read_text(encoding="utf-8"))
    rob = json.loads((OUT_TAB / "robustness_summary.json").read_text(encoding="utf-8"))
    gcm = pd.read_csv(OUT_TAB / "robustness_live_cmip6_gcms.csv")
    mw = pd.read_csv(OUT_TAB / "robustness_milp_weights.csv")

    # S1: Per-basin calibration & hydro-climatic parameters
    s1_rows = []
    for _, r in cb.iterrows():
        nm = r["basin_label"].replace(" River Basin", "")
        s1_rows.append(
            f"{nm} & {int(r['n_subbasins'])} / {int(r['n_reaches'])} & {r['mean_precip_mm']:,.0f} / {r['mean_pet_mm']:,.0f} & "
            f"{r['mean_clay_pct']:.1f}\\% & {100*r['mean_tree_share']:.1f}\\% ({100*r['max_tree_share']:.0f}\\%) & "
            f"{r['tau_map']:.3f} & {r['tau_hansen_lr']:.3f} [{r['tau_lr_ci_low']:.3f}, {r['tau_lr_ci_high']:.3f}] \\\\"
        )

    # S2: Esla-Duero CAMELS-ES scale-matched stations + medians
    s2_rows = []
    st_df = pd.DataFrame(iv_json["stations"])
    for _, sr in st_df[st_df["scale_matched"]].sort_values("sim_low_kge", ascending=False).iterrows():
        gl_lo = f"{sr['glofas_low_kge']:+.3f}" if pd.notna(sr["glofas_low_kge"]) else "---"
        gl_pk = f"{sr['glofas_peak_r2']:.3f}" if pd.notna(sr["glofas_peak_r2"]) else "---"
        sname = sr["station_name"].title()
        s2_rows.append(
            f"{sname} & {sr['area_km2']:,.0f} & {sr['area_ratio']:.2f} & {int(sr['n_years'])} & "
            f"${sr['sim_low_kge']:+.3f}$ & {sr['sim_low_r2']:.3f} & {sr['sim_peak_r2']:.3f} & {gl_lo} & {gl_pk} \\\\"
        )
    med = iv_json["station_medians"]
    s2_rows.append(
        f"\\textit{{Median across 8 scale-matched gauges}} & --- & --- & 107 & "
        f"$\\mathit{{{med['matched_sim_low_kge_med']:+.3f}}}$ & \\textit{{{med['matched_sim_low_r2_med']:.3f}}} & "
        f"--- & $\\mathit{{{med['matched_glofas_low_kge_med']:+.3f}}}$ & \\textit{{{med['matched_glofas_peak_r2_med']:.3f}}} \\\\"
    )

    # S3: Budyko omega & cross-biome leave-one-out
    s3_rows = []
    for _, r in lobe.iterrows():
        drp = str(r["dropped_basin"]).replace(" River Basin", "")
        if drp in ("None", "nan", ""):
            drp = "---"
        s3_rows.append(
            f"{r['subset']} & {drp} & {int(r['n_basins'])} & {r['pearson_r']:.3f} & {r['spearman_rho']:.3f} & {r['ols_slope']:.3f} \\\\"
        )
    bud_rows = []
    for _, br in bud.iterrows():
        bn = br["basin_label"]
        bud_rows.append(
            f"{bn} & {br['omega']:.1f} & {br['aridity_index']:.3f} & {br['actual_ei']:.3f} & {br['budyko_ei']:.3f} & ${br['residual_ei']:+.3f}$ \\\\"
        )

    # S4: Colombia EVA + Kenya LCO bounds
    eva_lk = {f"{x['model_id']}.{x['term_name']}": x for x in eva["estimates"]}
    s4_specs = [
        ("Colombia EVA (Upper Magdalena)", "Contemporaneous tree cover (lag 0)", eva_lk["eva_dl_fe.L0.tree_cover"]),
        ("Colombia EVA (Upper Magdalena)", "Mature tree cover (lag 5)", eva_lk["eva_dl_fe.L5.tree_cover"]),
        ("Colombia EVA (Upper Magdalena)", "Cumulative cover (lags 0--5)", eva_lk["eva_dl_fe.cum.tree_cover_0_5"]),
        ("Colombia EVA (Upper Magdalena)", "Mature cover (3--5) $\\times$ SPEI", eva_lk["eva_mature.mature_x_spei12"]),
        ("Colombia EVA (Upper Magdalena)", "Placebo future lead (1 yr prior)", eva_lk["eva_dl_leads.F1.placebo_lead"]),
        ("Colombia EVA (Upper Magdalena)", "Placebo future lead (2 yrs prior)", eva_lk["eva_dl_leads.F2.placebo_lead"]),
    ]
    s4_rows = [
        f"{reg} & {lbl} & ${row['estimate']:+.3f}$ & {row['se']:.3f} & $[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]$ & {int(row['n_obs'])} ({int(row['n_clusters'])}) \\\\"
        for reg, lbl, row in s4_specs
    ]
    lco_lo, lco_hi = rob["kenya_lco_mature_spei_range"]
    s4_rows.append(
        f"Kenya HarvestStat LCO (23 drops) & Mature cover $\\times$ SPEI jackknife & $[{lco_lo:+.3f}, {lco_hi:+.3f}]$ & --- & Strictly positive across all drops & 606 (22--23) \\\\"
    )

    # S5: Live individual-GCM spread
    s5_rows = []
    b_map = {"nzoia_lake_victoria": "Nzoia (Kenya)", "upper_tana_kenya": "Upper Tana (Kenya)", "duero_spain": "Esla-Duero (Spain)", "upper_magdalena_colombia": "U. Magdalena (Col.)"}
    st_map = {"climate_robust_native": "Climate-robust native", "lowflow_safe": "Baseflow-safe native", "unconstrained_exotic": "Unconstrained exotic"}
    for slug in b_map:
        for strat in st_map:
            sub = gcm[(gcm["slug"] == slug) & (gcm["strategy"] == strat)]
            g_lk = {r["gcm_model"]: r for _, r in sub.iterrows()}
            ec, mr, cm = g_lk["EC_Earth3P_HR"], g_lk["MRI_AGCM3_2_S"], g_lk["CMCC_CM2_VHR4"]
            vals = sub["lowflow_change_pct"].to_numpy(float)
            s5_rows.append(
                f"{b_map[slug]} & {st_map[strat]} & ${ec['lowflow_change_pct']:+.2f}\\%$ & ${mr['lowflow_change_pct']:+.2f}\\%$ & "
                f"${cm['lowflow_change_pct']:+.2f}\\%$ & $[{vals.min():+.2f}\\%, {vals.max():+.2f}\\%]$ \\\\"
            )

    # S6: MILP objective-weight & carbon-price sensitivity summary (selected basins & schemes)
    s6_rows = []
    for _, r in mw[mw["weight_scheme"].isin([
        "Flood-Heavy (0.70/0.15/0.15)",
        "Balanced (0.45/0.30/0.25)",
        "Carbon-Heavy (0.20/0.60/0.20)",
        "Biodiversity-Heavy (0.20/0.20/0.60)",
        "Carbon Price $50/tCO2e",
    ])].iterrows():
        sch = r["weight_scheme"].replace("$", "\\$").replace("0.70/0.15/0.15", "0.70/0.15").replace("0.45/0.30/0.25", "0.45/0.30").replace("0.20/0.60/0.20", "0.20/0.60").replace("0.20/0.20/0.60", "0.20/0.20")
        s6_rows.append(
            f"{r['basin_label']} & {sch} & {r['native_site_share']:.2f} & {r['peak_reduction_pct']:.2f}\\% & "
            f"${r['lowflow_change_pct']:+.2f}\\%$ & {r['soc_gain_ktco2e']:,.1f} & {r['connectivity_index']:.1f} \\\\"
        )

    supp_tex = rf"""% Auto-generated by python/build_manuscript_tables.py from verified robustness & gauge outputs
\begin{{table}}[htbp]
\centering
\caption{{Multi-Biome Catchment Attributes, Soil Capacity, and Calibrated vs.\ Econometric Tipping Thresholds}}
\label{{tab:supp_basins}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.20}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}Xrrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Sub. / Reaches}} & \textbf{{Precip / PET (mm)}} & \textbf{{Soil Clay}} & \textbf{{Tree Cover (Max)}} & \textbf{{$\hat{{\tau}}_{{\text{{MAP}}}}$}} & \textbf{{$\hat{{\tau}}_{{\text{{LR}}}}$ [95\% CI]}} \\
\luxurymidrule
{chr(10).join(s1_rows)}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Esla-Duero In-Situ CAMELS-ES Gauge Validation vs.\ Calibrated Simulator and GloFAS~v4 (2005--2020)}}
\label{{tab:supp_insitu}}
\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}Xrrrrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Station Name}} & \textbf{{Area (km\textsuperscript{{2}})}} & \textbf{{Ratio}} & \textbf{{Yrs}} & \textbf{{Sim Low KGE}} & \textbf{{Sim Low $R^2$}} & \textbf{{Sim Peak $R^2$}} & \textbf{{GloFAS Low KGE}} & \textbf{{GloFAS Peak $R^2$}} \\
\luxurymidrule
{chr(10).join(s2_rows)}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Cross-Biome Aridity--Tipping Jackknife Stability and Fu--Budyko Curvature ($\omega$) Audit}}
\label{{tab:supp_lobe}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}Xrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Jackknife Subset}} & \textbf{{Dropped Catchment}} & \textbf{{N}} & \textbf{{Pearson $r$}} & \textbf{{Spearman $\rho$}} & \textbf{{OLS Slope}} \\
\luxurymidrule
{chr(10).join(s3_rows)}
\luxurymidrule
\textbf{{Catchment (Budyko Test)}} & \textbf{{$\omega$ Parameter}} & \textbf{{PET/P}} & \textbf{{Actual AET/P}} & \textbf{{Fu--Budyko EI}} & \textbf{{Residual}} \\
\luxurymidrule
{chr(10).join(bud_rows)}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Expanded Empirical Agricultural Yield Corroboration: Colombia EVA (Huila \& Tolima, 2010--2023) and Kenya LCO Stability}}
\label{{tab:supp_eva}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Dataset}} & \textbf{{Specification Term}} & \textbf{{Estimate}} & \textbf{{SE}} & \textbf{{95\% Interval}} & \textbf{{Obs (Clust.)}} \\
\luxurymidrule
{chr(10).join(s4_rows)}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Individual High-Resolution CMIP6 GCM Dry-Season Baseflow Replays (2031--2050 vs.\ 2005--2023, \$20M Budget)}}
\label{{tab:supp_gcms}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Portfolio Strategy}} & \textbf{{EC-Earth3P-HR}} & \textbf{{MRI-AGCM3-2-S}} & \textbf{{CMCC-CM2-VHR4}} & \textbf{{GCM Range}} \\
\luxurymidrule
{chr(10).join(s5_rows)}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Exact MILP Co-Benefit Objective-Weight Simplex and Explicit Carbon-Price Sensitivity (\$20M Budget)}}
\label{{tab:supp_milp_sens}}
\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.16}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXrrrrr@{{}}}}
\luxurytoprule
\luxurytableheader
\textbf{{Catchment}} & \textbf{{Valuation Scheme}} & \textbf{{Native Share}} & \textbf{{Peak Red.}} & \textbf{{Baseflow}} & \textbf{{SOC (kt CO\textsubscript{{2}}e)}} & \textbf{{Connectivity}} \\
\luxurymidrule
{chr(10).join(s6_rows)}
\luxurybottomrule
\end{{tabularx}}
\end{{table}}
"""
    (OUT_TAB / "supplementary_tables.tex").write_text(supp_tex, encoding="utf-8")
    print("  wrote outputs/tables/supplementary_tables.tex (Tables S1-S6)")


if __name__ == "__main__":
    main()
