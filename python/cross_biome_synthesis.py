"""Cross-Biome Synthesis Engine across Multiple Calibrated River Basins.

Aggregates calibrated hydrological parameters, aridity index (PET/P), soil storage,
tipping thresholds (MAP and Hansen LR), flow-duration metrics, and MILP portfolio
trade-offs across contrasting global catchments to test aridity-threshold scaling.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats

import common as C

BIOME_BASINS = [
    ("nzoia_lake_victoria", "Nzoia River Basin (Kenya)", "Humid Tropical Highlands"),
    ("upper_tana_kenya", "Upper Tana River Basin (Kenya)", "Seasonal Semi-Arid Tropics"),
    ("duero_spain", "Esla-Duero River Basin (Spain)", "Mediterranean-Continental Temperate"),
    ("upper_magdalena_colombia", "Upper Magdalena River Basin (Colombia)", "Andean Montane Tropics"),
]


def _lookup_est(est: pd.DataFrame, model_id: str, outcome_var: str, term_name: str, lag_k: int | None = None):
    sub = est[(est["model_id"] == model_id) & (est["outcome_var"] == outcome_var) & (est["term_name"] == term_name)]
    if lag_k is not None:
        sub = sub[sub["lag_k"] == lag_k]
    if sub.empty:
        return None
    r = sub.iloc[0]
    return {
        "estimate": float(r["estimate"]),
        "se": None if pd.isna(r["std_error"]) else float(r["std_error"]),
        "ci_low": float(r["ci_low"]),
        "ci_high": float(r["ci_high"]),
        "n_obs": int(r["n_obs"]),
        "n_clusters": int(r["n_clusters"]),
    }


def synthesize_cross_biome(basins=BIOME_BASINS) -> dict:
    rows = []
    for slug, label, biome in basins:
        res_dir = C.ROOT / "results" / slug
        if not (res_dir / "calibration_metrics.json").exists():
            print(f"  [skip] missing snapshot {res_dir}")
            continue
        cm = json.loads((res_dir / "calibration_metrics.json").read_text(encoding="utf-8"))
        man = json.loads((res_dir / "ingestion_manifest.json").read_text(encoding="utf-8"))
        net = pd.read_csv(res_dir / "network.csv", dtype={"subbasin_id": str})
        sub_yr = pd.read_csv(res_dir / "subbasin_year_panel.csv", dtype={"subbasin_id": str})
        est = pd.read_csv(res_dir / "stata_estimates.csv")
        sol = pd.read_csv(res_dir / "portfolio_solutions.csv")

        mean_p = float(sub_yr["precip_mm"].mean())
        mean_pet = float(sub_yr["pet_mm"].mean())
        aridity = mean_pet / max(mean_p, 1.0)
        mean_tree = float(sub_yr["agro_cover_share"].mean())
        max_tree = float(sub_yr["agro_cover_share"].max())

        tau_lr = _lookup_est(est, "thr_hinge", "lq_low", "tau_hat")
        kink_low = _lookup_est(est, "thr_hinge", "lq_low", "kink_above_tau")
        spill_pk = _lookup_est(est, "spill_dl", "lq_peak", "cum.up_agro_cover_share", lag_k=2)

        # Compare mid-tier ($20M) baseflow-safe native vs unconstrained strategies
        budget_target = 20.0
        if not (sol["budget_musd"] == budget_target).any():
            budget_target = float(sol["budget_musd"].median())
        s20 = sol[sol["budget_musd"] == budget_target]
        safe = s20[s20["strategy"].isin(["lowflow_safe_native", "lowflow_safe"])]
        safe_row = safe.sort_values("peak_reduction_pct", ascending=False).iloc[0] if not safe.empty else None
        unc = s20[s20["strategy"].isin(["unconstrained_exotic", "unconstrained"])]
        unc_row = unc.sort_values("peak_reduction_pct", ascending=False).iloc[0] if not unc.empty else None

        rows.append({
            "slug": slug,
            "basin_label": label,
            "biome": biome,
            "n_subbasins": int(cm["n_subbasins"]),
            "total_area_km2": float(man["total_area_km2"]),
            "n_reaches": int(cm["n_gauged_subbasins"]),
            "n_gauge_years": int(cm["n_gauge_years"]),
            "mean_precip_mm": round(mean_p, 1),
            "mean_pet_mm": round(mean_pet, 1),
            "aridity_index": round(aridity, 3),
            "mean_clay_pct": round(float(net["clay_pct"].mean()), 1),
            "mean_smax_mm": round(float(net["soil_smax_mm"].mean()), 1),
            "mean_tree_share": round(mean_tree, 4),
            "max_tree_share": round(max_tree, 4),
            "tau_map": round(float(cm["tau_map"]), 3),
            "gamma_buf_map": round(float(cm["gamma_buf_map"]), 2),
            "kge_low": round(float(cm["q_low"]["kge"]), 3),
            "nse_low": round(float(cm["q_low"]["nse"]), 3),
            "kge_peak": round(float(cm["q_peak"]["kge"]), 3),
            "nse_peak": round(float(cm["q_peak"]["nse"]), 3),
            "tau_hansen_lr": round(tau_lr["estimate"], 3) if tau_lr else None,
            "tau_lr_ci_low": round(tau_lr["ci_low"], 3) if tau_lr else None,
            "tau_lr_ci_high": round(tau_lr["ci_high"], 3) if tau_lr else None,
            "kink_low": round(kink_low["estimate"], 3) if kink_low else None,
            "spill_pk_lag2": round(spill_pk["estimate"], 3) if spill_pk else None,
            "ref_budget_musd": budget_target,
            "safe_peak_red_pct": round(float(safe_row["peak_reduction_pct"]), 2) if safe_row is not None else None,
            "safe_lowflow_pct": round(float(safe_row["lowflow_change_pct"]), 2) if safe_row is not None else None,
            "unc_peak_red_pct": round(float(unc_row["peak_reduction_pct"]), 2) if unc_row is not None else None,
            "unc_lowflow_pct": round(float(unc_row["lowflow_change_pct"]), 2) if unc_row is not None else None,
        })

    df = pd.DataFrame(rows)
    out_dir = C.OUT / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cross_biome_synthesis.csv", index=False)

    scaling = {}
    if len(df) >= 3:
        slope, intercept, r_val, p_val, std_err = stats.linregress(df["aridity_index"], df["tau_map"])
        rho, p_spear = stats.spearmanr(df["aridity_index"], df["tau_map"])
        scaling = {
            "n_basins": int(len(df)),
            "ols_slope_tau_vs_aridity": round(float(slope), 4),
            "ols_intercept": round(float(intercept), 4),
            "pearson_r": round(float(r_val), 4),
            "ols_p_value": round(float(p_val), 4),
            "spearman_rho": round(float(rho), 4),
            "spearman_p_value": round(float(p_spear), 4),
        }

    payload = {"basins": rows, "aridity_threshold_scaling": scaling}
    (out_dir / "cross_biome_synthesis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [CROSS-BIOME] Synthesized {len(df)} catchments -> outputs/tables/cross_biome_synthesis.csv")
    if scaling:
        print(f"  Aridity scaling: tau = {scaling['ols_intercept']:.3f} + {scaling['ols_slope_tau_vs_aridity']:.3f} * (PET/P), r={scaling['pearson_r']:.3f}")
    return payload


if __name__ == "__main__":
    synthesize_cross_biome()
