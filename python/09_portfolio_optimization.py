"""Stage 09 - Exact MILP Multi-Objective Spatial Portfolio Optimization.

Upgrades greedy benefit-cost ranking to exact Mixed-Integer Linear Programming
(scipy.optimize.milp) over sub-basins x planting regimes (native, mixed, exotic)
x canopy increments:
  - Objective terms: Peak flood attenuation (%), Soil Organic Carbon (kt CO2e),
    Dendritic riparian biodiversity connectivity (local habitat + river corridor edges)
  - Constraints: Multiple-choice (at most 1 option per sub-basin), Budget <= B,
    Dry-season baseflow safety >= -L_max, Species-adjusted tipping probability <= P_max,
    and optional CMIP6 2031-2050 joint baseflow durability.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

import common as C

SPECIES_BIO_W = {"native": 1.00, "mixed": 0.65, "exotic": 0.25}


def is_pareto_efficient(costs: np.ndarray) -> np.ndarray:
    """Find non-dominated Pareto-efficient points (all columns are to be MAXIMIZED)."""
    n = costs.shape[0]
    is_efficient = np.ones(n, dtype=bool)
    seen = set()
    for i in range(n):
        key = tuple(np.round(costs[i], 8))
        if key in seen:
            is_efficient[i] = False
            continue
        seen.add(key)
        for j in range(n):
            if i == j:
                continue
            if np.all(costs[j] >= costs[i] - 1e-10) and np.any(costs[j] > costs[i] + 1e-10):
                is_efficient[i] = False
                break
    return is_efficient


def _load_cmip6_marginals(cfg: dict) -> pd.DataFrame | None:
    """Locate cached or interim CMIP6 marginal scenario effects for climate-robust MILP."""
    slug = str(cfg.get("run_id", "")).removesuffix("_v01")
    for p in [
        C.INTERIM / "scenario_effects_cmip6.csv",
        C.ROOT / "results" / slug / "scenario_effects_cmip6.csv",
        C.ROOT / "data" / "cache" / slug / "scenario_effects_cmip6.csv",
    ]:
        if p.exists():
            return pd.read_csv(p, dtype={"subbasin_id": str})
    return None


def _solve_milp_policy(
    df: pd.DataFrame,
    edges: list[tuple[str, str]],
    budget_musd: float,
    lf_cap: float | None,
    max_p_regime: float,
    allowed_regimes: list[str],
    obj_mode: str = "peak",
    cmip6_robust: bool = False,
    corridor_weight: float = 2.0,
    co_weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
    carbon_price_usd: float | None = None,
) -> tuple[list[dict], dict]:
    """Solve exact multiple-choice knapsack + linearized riparian corridor MILP."""
    cand = df[(df["cost_musd"] > 0) & (df["species_regime"].isin(allowed_regimes))].copy()
    if lf_cap is not None and lf_cap < 50.0:
        cand = cand[(cand["p_regime_adj"] <= max_p_regime) & (cand["d_q_low_exposure_pct"] >= -lf_cap)].copy()
        if cmip6_robust and "cmip6_d_q_low_pct" in cand.columns:
            cand = cand[cand["cmip6_d_q_low_pct"].isna() | (cand["cmip6_d_q_low_pct"] >= -lf_cap)].copy()

    cand = cand.reset_index(drop=True)
    m = len(cand)
    if m == 0:
        return [], {
            "cost_musd": 0.0, "n_sites": 0, "peak_reduction_pct": 0.0,
            "lowflow_change_pct": 0.0, "yield_gain_index": 0.0, "max_regime_prob": 0.0,
            "soc_gain_ktco2e": 0.0, "connectivity_index": 0.0, "solver": "scipy_milp",
        }

    # Build dendritic corridor variables z_e for edges whose endpoints both appear in cand
    cand_sbs = set(cand["subbasin_id"])
    act_edges = [(u, v) for (u, v) in edges if u in cand_sbs and v in cand_sbs]
    e_cnt = len(act_edges)
    n_vars = m + e_cnt

    sb_to_rows: dict[str, list[int]] = {}
    for idx, sb in enumerate(cand["subbasin_id"]):
        sb_to_rows.setdefault(sb, []).append(idx)

    # Objective vector c (min c^T y in scipy.optimize.milp)
    peak_gain = -cand["d_q_peak_exposure_pct"].to_numpy(float)
    bio_local = cand["bio_local_score"].to_numpy(float)
    soc_gain = cand["soc_gain_ktco2e"].to_numpy(float)
    w_bio_vec = cand["species_regime"].map(SPECIES_BIO_W).fillna(1.0).to_numpy(float)

    c_obj = np.zeros(n_vars, dtype=float)
    if obj_mode == "co_benefit":
        pk_scale = max(float(peak_gain.max()), 1e-6)
        soc_scale = max(float(soc_gain.max()), 1e-6)
        bio_scale = max(float(bio_local.max()), 1e-6)
        w_pk, w_soc, w_bio = co_weights
        if carbon_price_usd is not None and carbon_price_usd > 0.0:
            # Value 1 kt CO2e = 1,000 tCO2e * price_usd in MUSD alongside normalized flood/bio terms
            soc_val_musd = soc_gain * (float(carbon_price_usd) / 1000.0)
            c_obj[:m] = -(w_pk * peak_gain / pk_scale + w_soc * soc_val_musd + w_bio * bio_local / bio_scale)
        else:
            c_obj[:m] = -(w_pk * peak_gain / pk_scale + w_soc * soc_gain / soc_scale + w_bio * bio_local / bio_scale)
        c_obj[m:] = -w_bio * corridor_weight / bio_scale
    else:
        # Maximize peak flood reduction + tiny connectivity tie-breaker
        c_obj[:m] = -peak_gain - 1e-4 * bio_local
        c_obj[m:] = -1e-4 * corridor_weight

    # Constraints A_ub @ y <= b_ub
    rows_A = []
    ubs = []

    # 1. Multiple choice per sub-basin: sum_{(r,d) in b} x <= 1
    for sb, ridxs in sb_to_rows.items():
        row = np.zeros(n_vars, dtype=float)
        row[ridxs] = 1.0
        rows_A.append(row)
        ubs.append(1.0)

    # 2. Budget constraint: sum cost * x <= budget_musd
    row_b = np.zeros(n_vars, dtype=float)
    row_b[:m] = cand["cost_musd"].to_numpy(float)
    rows_A.append(row_b)
    ubs.append(float(budget_musd))

    # 3. Portfolio cumulative dry-season baseflow safety: sum (-dq_low) * x <= lf_cap
    if lf_cap is not None and lf_cap < 50.0:
        row_lf = np.zeros(n_vars, dtype=float)
        row_lf[:m] = -cand["d_q_low_exposure_pct"].to_numpy(float)
        rows_A.append(row_lf)
        ubs.append(float(lf_cap))
        if cmip6_robust and "cmip6_d_q_low_pct" in cand.columns and cand["cmip6_d_q_low_pct"].notna().any():
            row_cm = np.zeros(n_vars, dtype=float)
            row_cm[:m] = -cand["cmip6_d_q_low_pct"].fillna(cand["d_q_low_exposure_pct"]).to_numpy(float)
            rows_A.append(row_cm)
            ubs.append(float(lf_cap))

    # 4. Linearized riparian connectivity corridors: z_e - sum w_bio*x_u <= 0 and z_e - sum w_bio*x_v <= 0
    for k, (u, v) in enumerate(act_edges):
        ru = np.zeros(n_vars, dtype=float)
        ru[m + k] = 1.0
        ru[sb_to_rows[u]] = -w_bio_vec[sb_to_rows[u]]
        rows_A.append(ru)
        ubs.append(0.0)

        rv = np.zeros(n_vars, dtype=float)
        rv[m + k] = 1.0
        rv[sb_to_rows[v]] = -w_bio_vec[sb_to_rows[v]]
        rows_A.append(rv)
        ubs.append(0.0)

    A_mat = np.vstack(rows_A)
    b_ub = np.array(ubs, dtype=float)
    b_lb = np.full_like(b_ub, -np.inf)

    integrality = np.concatenate([np.ones(m, dtype=int), np.zeros(e_cnt, dtype=int)])
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))
    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A_mat, b_lb, b_ub))

    if not res.success:
        return [], {
            "cost_musd": 0.0, "n_sites": 0, "peak_reduction_pct": 0.0,
            "lowflow_change_pct": 0.0, "yield_gain_index": 0.0, "max_regime_prob": 0.0,
            "soc_gain_ktco2e": 0.0, "connectivity_index": 0.0, "solver": f"milp_infeasible({res.status})",
        }

    x_sol = np.round(res.x[:m]).astype(int)
    z_sol = np.clip(res.x[m:], 0.0, 1.0) if e_cnt > 0 else np.zeros(0)
    chosen_df = cand[x_sol == 1]

    selections = [
        {"subbasin_id": str(r["subbasin_id"]), "delta": float(r["delta"]), "species_regime": str(r["species_regime"])}
        for _, r in chosen_df.iterrows()
    ]
    conn = float(chosen_df["bio_local_score"].sum() + corridor_weight * z_sol.sum())
    metrics = {
        "cost_musd": float(chosen_df["cost_musd"].sum()),
        "n_sites": int(len(chosen_df)),
        "peak_reduction_pct": float((-chosen_df["d_q_peak_exposure_pct"]).sum()),
        "lowflow_change_pct": float(chosen_df["d_q_low_exposure_pct"].sum()),
        "yield_gain_index": float(chosen_df["yield_benefit"].sum() / 1000.0),
        "max_regime_prob": float(chosen_df["p_regime_adj"].max()) if len(chosen_df) else 0.0,
        "soc_gain_ktco2e": float(chosen_df["soc_gain_ktco2e"].sum()),
        "connectivity_index": conn,
        "solver": "scipy_milp",
    }
    return selections, metrics


def main():
    cfg = C.cli_config("Exact MILP Multi-Objective Portfolio Optimization")
    net = C.read_contract("network", cfg)
    post = pd.read_csv(C.PROCESSED / "posterior_tradeoffs.csv", dtype={"subbasin_id": str})
    draws = C.read_contract("simulation_draws", cfg)

    reg_path = C.INTERIM / "scenario_effects_regimes.csv"
    if reg_path.exists():
        scen = C.read_contract("scenario_effects_regimes", cfg)
    else:
        scen = C.read_contract("scenario_effects", cfg)
        scen["species_regime"] = "native"
        scen["soc_gain_ktco2e"] = 0.0
        scen["bio_local_score"] = scen["cropland_ha"] / 1000.0
        scen["eff_tau_ratio"] = 1.0

    df = scen.merge(post[["subbasin_id", "delta", "beta_mean", "p_regime"]], on=["subbasin_id", "delta"])
    tau_draws = draws["tau"].to_numpy(float)
    # Species-adjusted regime-shift exceedance probability P(A_after > tau * eff_tau_ratio)
    eff_tau_mat = tau_draws[None, :] * df["eff_tau_ratio"].to_numpy(float)[:, None]
    df["p_regime_adj"] = np.mean(df["cover_after"].to_numpy(float)[:, None] > eff_tau_mat, axis=1)
    df["yield_benefit"] = df["beta_mean"] * df["cropland_ha"] * df["delta"]

    cmip_df = _load_cmip6_marginals(cfg)
    if cmip_df is not None:
        df = df.merge(cmip_df[["subbasin_id", "delta", "cmip6_d_q_low_pct"]], on=["subbasin_id", "delta"], how="left")
        # Apply species excess-transpiration amplification penalty to CMIP6 delta too
        df["cmip6_d_q_low_pct"] = np.where(
            df["species_regime"] == "exotic",
            df["cmip6_d_q_low_pct"] - 0.35 * np.abs(df["cmip6_d_q_low_pct"]),
            df["cmip6_d_q_low_pct"],
        )

    sb_set = set(net["subbasin_id"].astype(str))
    edges = [
        (str(r["subbasin_id"]), str(r["downstream_id"]))
        for _, r in net.iterrows()
        if str(r["downstream_id"]) in sb_set
    ]

    budgets = [float(b) for b in cfg.get("portfolio_budget_levels_musd", [5, 10, 20, 40, 80, 160])]
    lowflow_caps = [float(c) for c in cfg.get("portfolio_lowflow_cap_pct", [0.0, 0.5, 1.0, 2.0, 100.0])]
    max_p_regime = float(cfg.get("portfolio_max_regime_prob", 0.5))

    solutions = []
    selections = []

    for b_limit in budgets:
        # 1. Backward-compatible baseflow-safe (native) & unconstrained (native) grids across lowflow_caps
        for lf_cap in lowflow_caps:
            is_unconstrained = lf_cap >= 50.0
            strategy_name = "unconstrained" if is_unconstrained else "lowflow_safe"
            sol_id = f"sol_B{int(b_limit)}_LF{str(lf_cap).replace('.', '_')}"
            sel, met = _solve_milp_policy(
                df, edges, b_limit, None if is_unconstrained else lf_cap, max_p_regime,
                allowed_regimes=["native"], obj_mode="peak", cmip6_robust=False,
            )
            solutions.append({
                "run_id": cfg["run_id"], "solution_id": sol_id, "strategy": strategy_name,
                "budget_musd": b_limit, "lowflow_loss_cap_pct": None if is_unconstrained else lf_cap,
                "pareto": 0, "species_policy": "native_only", "climate_robust": 0, **met,
            })
            for item in sel:
                selections.append({"solution_id": sol_id, **item})

        # 2. Multi-regime & co-benefit MILP policies (tested cleanly with LF=1.0% cap for safe vs unconstrained exotic)
        extra_specs = [
            ("lowflow_safe_mixed", 1.0, ["native", "mixed", "exotic"], "peak", False, "mixed_allowed"),
            ("unconstrained_exotic", None, ["native", "mixed", "exotic"], "peak", False, "exotic_allowed"),
            ("co_benefit_balanced", 1.0, ["native", "mixed"], "co_benefit", False, "native_or_mixed"),
        ]
        if cmip_df is not None:
            extra_specs.append(("climate_robust_native", 0.5, ["native"], "peak", True, "native_only"))

        for sname, cap, regs, omode, crob, sp_pol in extra_specs:
            sol_id = f"sol_B{int(b_limit)}_{sname}"
            sel, met = _solve_milp_policy(
                df, edges, b_limit, cap, max_p_regime, allowed_regimes=regs,
                obj_mode=omode, cmip6_robust=crob,
            )
            solutions.append({
                "run_id": cfg["run_id"], "solution_id": sol_id, "strategy": sname,
                "budget_musd": b_limit, "lowflow_loss_cap_pct": cap,
                "pareto": 0, "species_policy": sp_pol, "climate_robust": int(crob), **met,
            })
            for item in sel:
                selections.append({"solution_id": sol_id, **item})

    sol_df = pd.DataFrame(solutions)
    # Pareto frontier evaluated across legacy native strategies first + overall 5D frontier
    obj_matrix = np.column_stack([
        sol_df["peak_reduction_pct"].values,
        sol_df["lowflow_change_pct"].values,
        sol_df["soc_gain_ktco2e"].values,
        sol_df["connectivity_index"].values,
        -sol_df["cost_musd"].values,
    ])
    sol_df["pareto"] = is_pareto_efficient(obj_matrix).astype(int)

    sel_df = pd.DataFrame(selections)
    if not sel_df.empty:
        sel_df.insert(0, "run_id", cfg["run_id"])
    else:
        sel_df = pd.DataFrame(columns=["run_id", "solution_id", "subbasin_id", "delta", "species_regime"])

    C.write_contract(sol_df, "portfolio_solutions", cfg)
    C.write_contract(sel_df, "portfolio_selection", cfg)
    print(f"  Exact MILP solved {len(sol_df)} portfolio solutions ({int(sol_df['pareto'].sum())} 5D Pareto-efficient points)")


if __name__ == "__main__":
    main()
