"""Open-source Econometric Engine for NbS Watershed Pipeline.
Implements Panel Fixed Effects with Distributed Lags and Hansen (2000) Threshold Regression
using NumPy and SciPy. This ensures the entire pipeline runs seamlessly even when Stata is not installed.
Outputs identical schema to Stata Handoff B (stata_estimates.csv and panel_residuals.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats

import common as C


def fe_within_transform(y: np.ndarray, X: np.ndarray, entities: np.ndarray):
    """Frisch-Waugh-Lovell within transformation (demeaning by entity)."""
    unique_entities, inv = np.unique(entities, return_inverse=True)
    counts = np.bincount(inv)
    y_mean = np.bincount(inv, weights=y) / counts
    y_tilde = y - y_mean[inv]
    
    X_tilde = np.empty_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        col_mean = np.bincount(inv, weights=col) / counts
        X_tilde[:, j] = col - col_mean[inv]
        
    return y_tilde, X_tilde


def cluster_robust_ols(y_tilde: np.ndarray, X_tilde: np.ndarray, clusters: np.ndarray, df_absorb: int = 0):
    """OLS on demeaned data with cluster-robust standard errors (G / (G-1) * (N-1) / (N-K) sandwich)."""
    N, K = X_tilde.shape
    unique_clusters, inv_clust = np.unique(clusters, return_inverse=True)
    G = len(unique_clusters)
    
    # OLS coefficients: (X'X)^(-1) X'y
    XtX = X_tilde.T @ X_tilde
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X_tilde.T @ y_tilde)
    
    # Residuals
    e = y_tilde - X_tilde @ beta
    
    # Cluster meat matrix: sum_g (X_g' e_g e_g' X_g)
    meat = np.zeros((K, K), dtype=float)
    for g in range(G):
        idx = (inv_clust == g)
        if not np.any(idx):
            continue
        X_g = X_tilde[idx]
        e_g = e[idx]
        score_g = X_g.T @ e_g
        meat += np.outer(score_g, score_g)
        
    # Finite-sample degrees of freedom correction
    df_c = (G / (G - 1)) * ((N - 1) / (N - K - df_absorb))
    V = df_c * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(V)))
    
    # 95% critical value based on t(G-1)
    crit = stats.t.ppf(0.975, df=G - 1)
    ci_low = beta - crit * se
    ci_high = beta + crit * se
    
    return beta, se, ci_low, ci_high, V, e, N, G


def run_opensource_panel_models(cfg: dict):
    print("  Running Open-Source Panel Models (Python / NumPy / SciPy)...")
    K = cfg["max_lag_years"]
    
    # Load analysis panel
    sub_panel = C.read_contract("subbasin_year_panel", cfg)
    cl_panel = C.read_contract("cluster_year_panel", cfg)
    hh_raw = pd.read_csv(C.RAW / "household_panel.csv", dtype=str)
    
    # Cast types
    for col in ["log_yield_ha", "farm_size_ha", "fert_kg_ha", "plot_slope_deg"]:
        hh_raw[col] = pd.to_numeric(hh_raw[col])
    hh_raw["year"] = hh_raw["year"].astype(int)
    
    # Merge panels
    df = hh_raw.merge(cl_panel[["cluster_id", "year", "subbasin_id"]], on=["cluster_id", "year"])
    
    # Extract subbasin lags
    sub_lags = sub_panel[["subbasin_id", "year", "agro_cover_share", "spei_12", "region_id"]].sort_values(["subbasin_id", "year"])
    for k in range(K + 1):
        sub_lags[f"A_L{k}"] = sub_lags.groupby("subbasin_id")["agro_cover_share"].shift(k)
        sub_lags[f"AxS_L{k}"] = sub_lags[f"A_L{k}"] * sub_lags["spei_12"]
    
    # Merge lags onto household data
    df = df.merge(sub_lags, on=["subbasin_id", "year"])
    df = df.dropna(subset=[f"A_L{K}", "log_yield_ha"]).copy()
    
    # Controls
    df["log_farm_size"] = np.log(df["farm_size_ha"])
    df["fert_100kg"] = df["fert_kg_ha"] / 100.0
    
    # Region-year dummies
    df["reg_year"] = df["region_id"] + "_" + df["year"].astype(str)
    ry_dummies = pd.get_dummies(df["reg_year"], drop_first=True, dtype=float)
    
    base_controls = ["log_farm_size", "fert_100kg", "plot_slope_deg"]
    
    estimates = []
    
    # --- Model 1: Distributed Lag (H1) ---
    lag_cols = [f"A_L{k}" for k in range(K + 1)]
    X_cols = lag_cols + ["spei_12"] + base_controls
    X_mat = np.column_stack([df[X_cols].values, ry_dummies.values])
    y_mat = df["log_yield_ha"].values
    
    # Within transform by household
    y_tilde, X_tilde = fe_within_transform(y_mat, X_mat, df["hh_id"].values)
    b, se, ci_l, ci_h, V, e, N_obs, G_clust = cluster_robust_ols(y_tilde, X_tilde, df["subbasin_id"].values)
    
    for k in range(K + 1):
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "dl_fe", "outcome_var": "log_yield_ha",
            "term_name": f"L{k}.agro_cover_share", "lag_k": k,
            "estimate": b[k], "std_error": se[k], "ci_low": ci_l[k], "ci_high": ci_h[k],
            "n_obs": N_obs, "n_clusters": G_clust
        })
    estimates.append({
        "run_id": cfg["run_id"], "model_id": "dl_fe", "outcome_var": "log_yield_ha",
        "term_name": "shock", "lag_k": 0,
        "estimate": b[K + 1], "std_error": se[K + 1], "ci_low": ci_l[K + 1], "ci_high": ci_h[K + 1],
        "n_obs": N_obs, "n_clusters": G_clust
    })
    
    # Cumulative linear combinations
    for k in range(K + 1):
        w = np.zeros(len(b))
        w[:k + 1] = 1.0
        cum_b = float(w @ b)
        cum_se = float(np.sqrt(w @ V @ w))
        crit = stats.t.ppf(0.975, df=G_clust - 1)
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "dl_fe", "outcome_var": "log_yield_ha",
            "term_name": "cum.agro_cover_share", "lag_k": k,
            "estimate": cum_b, "std_error": cum_se,
            "ci_low": cum_b - crit * cum_se, "ci_high": cum_b + crit * cum_se,
            "n_obs": N_obs, "n_clusters": G_clust
        })
        
    # --- Model 2: Distributed Lag with Shock Interaction (H3) ---
    inter_cols = [f"AxS_L{k}" for k in range(K + 1)]
    X_cols_m2 = lag_cols + inter_cols + ["spei_12"] + base_controls
    X_mat_m2 = np.column_stack([df[X_cols_m2].values, ry_dummies.values])
    y_tilde_m2, X_tilde_m2 = fe_within_transform(y_mat, X_mat_m2, df["hh_id"].values)
    b2, se2, ci_l2, ci_h2, V2, e2, N2, G2 = cluster_robust_ols(y_tilde_m2, X_tilde_m2, df["subbasin_id"].values)
    
    for k in range(K + 1):
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "dl_fe_shock", "outcome_var": "log_yield_ha",
            "term_name": f"L{k}.agro_cover_share", "lag_k": k,
            "estimate": b2[k], "std_error": se2[k], "ci_low": ci_l2[k], "ci_high": ci_h2[k],
            "n_obs": N2, "n_clusters": G2
        })
        idx_inter = K + 1 + k
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "dl_fe_shock", "outcome_var": "log_yield_ha",
            "term_name": f"L{k}.agro_cover_share#shock", "lag_k": k,
            "estimate": b2[idx_inter], "std_error": se2[idx_inter],
            "ci_low": ci_l2[idx_inter], "ci_high": ci_h2[idx_inter],
            "n_obs": N2, "n_clusters": G2
        })
        
    for k in range(K + 1):
        # cum.normal (shock = 0)
        w_n = np.zeros(len(b2))
        w_n[:k + 1] = 1.0
        cum_b_n = float(w_n @ b2)
        cum_se_n = float(np.sqrt(w_n @ V2 @ w_n))
        crit = stats.t.ppf(0.975, df=G2 - 1)
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "dl_fe_shock", "outcome_var": "log_yield_ha",
            "term_name": "cum.normal", "lag_k": k,
            "estimate": cum_b_n, "std_error": cum_se_n,
            "ci_low": cum_b_n - crit * cum_se_n, "ci_high": cum_b_n + crit * cum_se_n,
            "n_obs": N2, "n_clusters": G2
        })
        
        # cum.drought_spei_m1.5 (shock = -1.5)
        w_d = np.zeros(len(b2))
        w_d[:k + 1] = 1.0
        w_d[K + 1: K + 1 + k + 1] = -1.5
        cum_b_d = float(w_d @ b2)
        cum_se_d = float(np.sqrt(w_d @ V2 @ w_d))
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "dl_fe_shock", "outcome_var": "log_yield_ha",
            "term_name": "cum.drought_spei_m1.5", "lag_k": k,
            "estimate": cum_b_d, "std_error": cum_se_d,
            "ci_low": cum_b_d - crit * cum_se_d, "ci_high": cum_b_d + crit * cum_se_d,
            "n_obs": N2, "n_clusters": G2
        })

    # --- Frisch-Waugh-Lovell residuals for R Stage 07 ---
    # ry: log_yield_ha orthogonal to controls and FEs
    # ra: mature canopy orthogonal to controls and FEs
    df["A_mature"] = df[[f"A_L{k}" for k in range(3, K + 1)]].mean(axis=1)
    X_fwl = np.column_stack([df[["spei_12"] + base_controls].values, ry_dummies.values])
    y_res, _ = fe_within_transform(y_mat, X_fwl, df["hh_id"].values)
    a_res, _ = fe_within_transform(df["A_mature"].values, X_fwl, df["hh_id"].values)
    
    resid_df = pd.DataFrame({
        "hh_id": df["hh_id"].values,
        "subbasin_id": df["subbasin_id"].values,
        "year": df["year"].values,
        "ry": y_res,
        "ra": a_res
    })
    C.write_contract(resid_df, "panel_residuals", cfg)

    # --- Model 3: Hansen Threshold Regression on Downstream Flows (H2) ---
    gauged = sub_panel[sub_panel["gauged"] == 1].copy()
    gauged["lq_low"] = np.log(np.maximum(gauged["q_low_obs_mm"], 1e-4))
    gauged["lq_peak"] = np.log(np.maximum(gauged["q_peak_obs_mm"], 1e-4))
    gauged["lprecip"] = np.log(gauged["precip_mm"])
    gauged["lpet"] = np.log(gauged["pet_mm"])
    gauged = gauged.dropna(subset=["lq_low", "contrib_agro_cover_share"]).copy()
    
    yr_dummies_g = pd.get_dummies(gauged["year"], drop_first=True, dtype=float)
    X_base_g = np.column_stack([gauged[["lprecip", "lpet"]].values, yr_dummies_g.values])
    
    lo_tau = np.percentile(gauged["contrib_agro_cover_share"], 10)
    hi_tau = np.percentile(gauged["contrib_agro_cover_share"], 90)
    grid_tau = np.linspace(lo_tau, hi_tau, 41)
    
    thr_records = []
    for y_var in ["lq_low", "lq_peak"]:
        y_vals = gauged[y_var].values
        best_rss = 1e12
        best_tau = None
        rss_list = []
        
        for tau in grid_tau:
            hinge = np.maximum(0.0, gauged["contrib_agro_cover_share"].values - tau)
            X_full = np.column_stack([gauged["contrib_agro_cover_share"].values, hinge, X_base_g])
            y_tilde_g, X_tilde_g = fe_within_transform(y_vals, X_full, gauged["subbasin_id"].values)
            # OLS
            XtX = X_tilde_g.T @ X_tilde_g
            beta_g = np.linalg.pinv(XtX) @ (X_tilde_g.T @ y_tilde_g)
            resids = y_tilde_g - X_tilde_g @ beta_g
            rss = float(np.sum(resids ** 2))
            rss_list.append((tau, rss))
            if rss < best_rss:
                best_rss = rss
                best_tau = tau
                
        # Confidence interval via Hansen LR inversion (c = 7.35)
        ci_lo, ci_hi = None, None
        for tau, rss in rss_list:
            lr = len(y_vals) * (rss - best_rss) / best_rss
            thr_records.append({
                "outcome_var": y_var, "tau": tau, "rss": rss, "lr": lr, "n_obs": len(y_vals)
            })
            if lr <= 7.35:
                if ci_lo is None:
                    ci_lo = tau
                ci_hi = tau
                
        # Estimate with best tau
        hinge_opt = np.maximum(0.0, gauged["contrib_agro_cover_share"].values - best_tau)
        X_opt = np.column_stack([gauged["contrib_agro_cover_share"].values, hinge_opt, X_base_g])
        y_tilde_opt, X_tilde_opt = fe_within_transform(y_vals, X_opt, gauged["subbasin_id"].values)
        b_opt, se_opt, ci_l_opt, ci_h_opt, V_opt, _, n_g, G_g = cluster_robust_ols(
            y_tilde_opt, X_tilde_opt, gauged["subbasin_id"].values
        )
        
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "thr_hinge", "outcome_var": y_var,
            "term_name": "slope_below_tau", "lag_k": 0,
            "estimate": b_opt[0], "std_error": se_opt[0], "ci_low": ci_l_opt[0], "ci_high": ci_h_opt[0],
            "n_obs": n_g, "n_clusters": G_g
        })
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "thr_hinge", "outcome_var": y_var,
            "term_name": "kink_above_tau", "lag_k": 0,
            "estimate": b_opt[1], "std_error": se_opt[1], "ci_low": ci_l_opt[1], "ci_high": ci_h_opt[1],
            "n_obs": n_g, "n_clusters": G_g
        })
        # Above tau slope
        b_above = b_opt[0] + b_opt[1]
        se_above = np.sqrt(V_opt[0, 0] + V_opt[1, 1] + 2 * V_opt[0, 1])
        crit_g = stats.t.ppf(0.975, df=G_g - 1)
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "thr_hinge", "outcome_var": y_var,
            "term_name": "slope_above_tau", "lag_k": 0,
            "estimate": b_above, "std_error": se_above,
            "ci_low": b_above - crit_g * se_above, "ci_high": b_above + crit_g * se_above,
            "n_obs": n_g, "n_clusters": G_g
        })
        estimates.append({
            "run_id": cfg["run_id"], "model_id": "thr_hinge", "outcome_var": y_var,
            "term_name": "tau_hat", "lag_k": 0,
            "estimate": best_tau, "std_error": 0.0,
            "ci_low": ci_lo if ci_lo is not None else best_tau,
            "ci_high": ci_hi if ci_hi is not None else best_tau,
            "n_obs": n_g, "n_clusters": G_g
        })

    est_df = pd.DataFrame(estimates)
    C.write_contract(est_df, "stata_estimates", cfg)
    
    thr_df = pd.DataFrame(thr_records)
    C.write_contract(thr_df, "threshold_profile", cfg)
    print("  Open-Source Econometric Engine completed successfully.")


if __name__ == "__main__":
    cfg = C.cli_config("Open-source econometric engine")
    run_opensource_panel_models(cfg)
