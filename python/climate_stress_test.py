"""Phase 3A - IPCC AR6 CMIP6 Regional Stress-Testing for Calibrated Portfolios.

For every calibrated catchment snapshot:
  1. Applies IPCC AR6 WGI regional CMIP6 delta-change envelopes (default, deterministic)
     or optional live Open-Meteo CMIP6 GCM daily runs (--live-cmip6) with FAO-calibrated
     Hargreaves-Samani reference evapotranspiration to historical sub-basin monthly forcing:
       - Historical (2005-2023)
       - CMIP6 SSP2-4.5 (2041-2060 regional trajectory)
       - CMIP6 SSP5-8.5 (2071-2090 high-warming regional trajectory)
       - Compound Drought Stress (+warming & multi-year precipitation deficit)
  2. Replays each optimized portfolio (Baseflow-Safe Native, Climate-Robust Native,
     Co-Benefit Balanced, and Unconstrained Exotic) through the calibrated hydrological
     simulator to test dry-season baseflow durability.
  3. Exports sub-basin marginal SSP5-8.5 scenario effects (scenario_effects_cmip6.csv)
     so Stage 09 MILP solves climate-robust portfolios enforcing baseflow safety jointly
     across historical and future stress regimes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import requests

import common as C
import hydro_model as hm

CMIP6_MODELS = "EC_Earth3P_HR,MRI_AGCM3_2_S,CMCC_CM2_VHR4"

# IPCC AR6 WGI regional mid/late-century perturbation factors:
# {regime_name: (pet_mult, dry_season_p_mult, wet_season_p_mult)}
AR6_REGIONAL_ENVELOPES = {
    "nzoia_lake_victoria": {
        "CMIP6 SSP2-4.5 (2041-2060)": (1.08, 0.94, 1.08),
        "CMIP6 SSP5-8.5 (2071-2090)": (1.18, 0.85, 1.14),
        "Compound Drought Stress": (1.22, 0.80, 0.80),
    },
    "upper_tana_kenya": {
        "CMIP6 SSP2-4.5 (2041-2060)": (1.08, 0.94, 1.08),
        "CMIP6 SSP5-8.5 (2071-2090)": (1.18, 0.85, 1.14),
        "Compound Drought Stress": (1.22, 0.80, 0.80),
    },
    "duero_spain": {
        "CMIP6 SSP2-4.5 (2041-2060)": (1.10, 0.85, 0.94),
        "CMIP6 SSP5-8.5 (2071-2090)": (1.22, 0.72, 0.88),
        "Compound Drought Stress": (1.26, 0.70, 0.70),
    },
    "upper_magdalena_colombia": {
        "CMIP6 SSP2-4.5 (2041-2060)": (1.08, 0.92, 1.06),
        "CMIP6 SSP5-8.5 (2071-2090)": (1.18, 0.82, 1.12),
        "Compound Drought Stress": (1.22, 0.80, 0.80),
    },
}


def _http_get_json(url: str, params: dict, timeout: int = 90, retries: int = 4):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                wait = float(ra) + 2.0 if ra and ra.isdigit() else 65.0
                if wait > 300.0:
                    raise RuntimeError(f"CMIP6 API hourly quota exceeded (Retry-After={wait:.0f}s)")
                time.sleep(wait)
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(4.0 * (2 ** attempt))
                continue
            raise RuntimeError(f"CMIP6 API HTTP {r.status_code}: {r.text[:250]}")
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(4.0 * (2 ** attempt))
    raise RuntimeError("Exhausted retries on CMIP6 Climate API")


def _extract_model_series(d: dict, col_prefix: str) -> pd.Series:
    cols = [k for k in d.keys() if k.startswith(col_prefix)]
    if not cols:
        raise KeyError(f"No columns matching '{col_prefix}'")
    arrs = [np.asarray(pd.to_numeric(d[k], errors="coerce"), dtype=float) for k in cols]
    mat = np.vstack(arrs)
    valid = np.isfinite(mat)
    cnt = valid.sum(axis=0)
    tot = np.where(valid, mat, 0.0).sum(axis=0)
    return pd.Series(np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan))


def _hargreaves_et0_daily(dates: pd.DatetimeIndex, lat_deg: float, tmax: pd.Series, tmin: pd.Series, tmean: pd.Series) -> pd.Series:
    doy = np.asarray(dates.dayofyear, dtype=float)
    phi = np.radians(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -0.9999, 0.9999))
    ra_mm = 0.408 * (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )
    tm = tmean.to_numpy(dtype=float)
    dtr = np.maximum(tmax.to_numpy(dtype=float) - tmin.to_numpy(dtype=float), 0.5)
    return pd.Series(np.clip(0.0023 * ra_mm * np.maximum(tm + 17.8, 0.0) * np.sqrt(dtr), 0.1, 15.0))


def _raw_dir_for_slug(slug: str) -> Path:
    man = C.ROOT / "results" / slug / "ingestion_manifest.json"
    if man.exists():
        bid = json.loads(man.read_text(encoding="utf-8")).get("basin_id", "").lower()
        if bid and (C.ROOT / "data" / f"raw_{bid}").exists():
            return C.ROOT / "data" / f"raw_{bid}"
    cand = C.ROOT / "data" / f"raw_{slug}"
    return cand if cand.exists() else C.RAW


def fetch_cmip6_monthly(slug: str, subbasins: pd.DataFrame, y0: int = 2031, y1: int = 2050) -> pd.DataFrame:
    cache_path = C.ROOT / "data" / "cache" / slug / "cmip6_monthly.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path, dtype={"subbasin_id": str})
    import geopandas as gpd
    gdf = gpd.read_file(_raw_dir_for_slug(slug) / "basin_subbasins.gpkg")
    gdf["subbasin_id"] = gdf["subbasin_id"].astype(str)
    rep = gdf.geometry.representative_point()
    gdf["rep_lat"], gdf["rep_lon"] = rep.y, rep.x
    pts = subbasins[["subbasin_id"]].merge(gdf[["subbasin_id", "rep_lat", "rep_lon"]], on="subbasin_id")
    pts["cell_lat"] = np.round(pts["rep_lat"] * 2.0) / 2.0
    pts["cell_lon"] = np.round(pts["rep_lon"] * 2.0) / 2.0
    cells = pts[["cell_lat", "cell_lon"]].drop_duplicates().reset_index(drop=True)
    part_dir = cache_path.parent / "cmip6_cells"
    part_dir.mkdir(parents=True, exist_ok=True)
    cell_frames = {}
    for idx, crow in cells.iterrows():
        clat, clon = float(crow["cell_lat"]), float(crow["cell_lon"])
        cfile = part_dir / f"cell_{clat:.2f}_{clon:.2f}.csv"
        if cfile.exists():
            cell_frames[(clat, clon)] = pd.read_csv(cfile)
            continue
        data = _http_get_json(
            "https://climate-api.open-meteo.com/v1/climate",
            params={
                "latitude": f"{clat:.4f}", "longitude": f"{clon:.4f}",
                "start_date": f"{y0}-01-01", "end_date": f"{y1}-12-31",
                "models": CMIP6_MODELS,
                "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,temperature_2m_mean",
            },
            timeout=120,
        )
        d = data["daily"]
        dates = pd.to_datetime(d["time"])
        et0_d = _hargreaves_et0_daily(
            dates, clat,
            _extract_model_series(d, "temperature_2m_max"),
            _extract_model_series(d, "temperature_2m_min"),
            _extract_model_series(d, "temperature_2m_mean"),
        )
        df_d = pd.DataFrame({"date": dates, "precip_mm": _extract_model_series(d, "precipitation_sum"), "pet_mm": et0_d})
        df_d["year"], df_d["month"] = df_d["date"].dt.year, df_d["date"].dt.month
        m = df_d.groupby(["year", "month"], as_index=False).agg(precip_mm=("precip_mm", "sum"), pet_mm=("pet_mm", "sum"))
        m["precip_mm"] = m["precip_mm"].clip(lower=0.0)
        m["pet_mm"] = m["pet_mm"].clip(lower=5.0)
        m.to_csv(cfile, index=False, float_format="%.6g")
        cell_frames[(clat, clon)] = m
        if idx + 1 < len(cells):
            time.sleep(2.5)
    rows = []
    for _, prow in pts.iterrows():
        m = cell_frames[(float(prow["cell_lat"]), float(prow["cell_lon"]))].copy()
        m["subbasin_id"] = prow["subbasin_id"]
        rows.append(m[["subbasin_id", "year", "month", "precip_mm", "pet_mm"]])
    out = pd.concat(rows, ignore_index=True).sort_values(["subbasin_id", "year", "month"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False, float_format="%.6g")
    return out


def _build_ssp_arrays(P_hist: np.ndarray, PET_hist: np.ndarray, pet_mult: float, dry_p_mult: float, wet_p_mult: float):
    Y = P_hist.shape[0] // 12
    P_m = P_hist.reshape(Y, 12, -1)
    clim_m = P_m.mean(axis=0)
    med_m = np.median(clim_m, axis=0, keepdims=True)
    scale = np.where(clim_m < med_m, dry_p_mult, wet_p_mult)[None, :, :]
    return (P_m * scale).reshape(P_hist.shape), PET_hist * pet_mult


def run_basin_stress_test(slug: str, config_path: str | Path, live_cmip6: bool = False) -> pd.DataFrame:
    cfg = C.load_config(config_path)
    raw_dir = _raw_dir_for_slug(slug)
    res_dir = C.ROOT / "results" / slug
    cm = json.loads((res_dir / "calibration_metrics.json").read_text(encoding="utf-8"))

    sub = pd.read_csv(raw_dir / "subbasins.csv", dtype={"subbasin_id": str})
    net = pd.read_csv(res_dir / "network.csv", dtype={"subbasin_id": str})
    clim_hist = pd.read_csv(raw_dir / "climate_monthly.csv", dtype={"subbasin_id": str}).sort_values(["year", "month"])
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

    env = AR6_REGIONAL_ENVELOPES.get(slug, AR6_REGIONAL_ENVELOPES["nzoia_lake_victoria"])
    P_245, PET_245 = _build_ssp_arrays(P_hist, PET_hist, *env["CMIP6 SSP2-4.5 (2041-2060)"])
    P_585, PET_585 = _build_ssp_arrays(P_hist, PET_hist, *env["CMIP6 SSP5-8.5 (2071-2090)"])
    P_cmp, PET_cmp = _build_ssp_arrays(P_hist, PET_hist, *env["Compound Drought Stress"])

    regimes = [
        ("Historical (2005-2023)", P_hist, PET_hist),
        ("CMIP6 SSP2-4.5 (2041-2060)", P_245, PET_245),
        ("CMIP6 SSP5-8.5 (2071-2090)", P_585, PET_585),
        ("Compound Drought Stress", P_cmp, PET_cmp),
    ]
    if live_cmip6:
        clim_cmip6 = fetch_cmip6_monthly(slug, sub, 2031, 2050).sort_values(["year", "month"])
        P_live = clim_cmip6.pivot_table(index=["year", "month"], columns="subbasin_id", values="precip_mm")[ids].to_numpy()
        PET_live = clim_cmip6.pivot_table(index=["year", "month"], columns="subbasin_id", values="pet_mm")[ids].to_numpy()
        regimes.append(("CMIP6 Live GCMs (2031-2050)", P_live, PET_live))

    # Replay representative $20M portfolios across strategies
    target_b = 20.0 if (sol["budget_musd"] == 20.0).any() else float(sol["budget_musd"].median())
    rep_sols = []
    for strat_group in (["lowflow_safe"], ["climate_robust_native"], ["co_benefit_balanced"], ["unconstrained_exotic"]):
        sub_s = sol[(sol["budget_musd"] == target_b) & (sol["strategy"].isin(strat_group))]
        if not sub_s.empty:
            if strat_group == ["lowflow_safe"]:
                # Prefer strict 1.0% or 0.5% baseflow-safe native cap when available
                pref = sub_s[sub_s["lowflow_loss_cap_pct"] == 1.0]
                row = pref.iloc[0] if not pref.empty else sub_s.sort_values("peak_reduction_pct", ascending=False).iloc[0]
            else:
                row = sub_s.sort_values("peak_reduction_pct", ascending=False).iloc[0]
            rep_sols.append(row)

    has_sp = "species_regime" in sel.columns
    sp_map = {"native": 0.0, "mixed": 0.35, "exotic": 1.0}
    mat_map = {"native": 0.0, "mixed": -0.4, "exotic": -1.0}

    stress_rows = []
    for sr in rep_sols:
        sid = sr["solution_id"]
        psel = sel[sel["solution_id"] == sid]
        delta_vec = np.zeros(len(ids))
        euc_vec = np.zeros(len(ids))
        d_lookup = dict(zip(psel["subbasin_id"], psel["delta"]))
        sp_lookup = dict(zip(psel["subbasin_id"], psel["species_regime"])) if has_sp else {}
        for idx, sb in enumerate(ids):
            if sb in d_lookup:
                delta_vec[idx] = float(d_lookup[sb])
                euc_vec[idx] = sp_map.get(str(sp_lookup.get(sb, "native")), 0.0)
        a_port = np.clip(a0 + delta_vec, 0.01, 0.95)
        dom_regime = str(psel["species_regime"].mode().iloc[0]) if (has_sp and not psel.empty) else "native"

        for rname, Pr, PETr in regimes:
            Yr = Pr.shape[0] // 12
            spin = 2
            Ar_base = np.repeat(a0[None, :], Yr, axis=0)
            Ar_port = np.repeat(a_port[None, :], Yr, axis=0)
            p_b = dict(p_cal)
            p_p = dict(p_cal, species_eucalyptus_share=euc_vec[None, :], species_maturation_shift=mat_map.get(dom_regime, 0.0))

            sim_b = hm.simulate(Pr, PETr, Ar_base, smax, area, U, p_b, K, A_pre=np.repeat(a0[None, :], K, axis=0), keep=("q_low_mm", "q_peak_mm"))
            sim_p = hm.simulate(Pr, PETr, Ar_port, smax, area, U, p_p, K, A_pre=np.repeat(a_port[None, :], K, axis=0), keep=("q_low_mm", "q_peak_mm"))

            lo_b = sim_b["q_low_mm"][0, spin:].mean(0)
            pk_b = sim_b["q_peak_mm"][0, spin:].mean(0)
            lo_p = sim_p["q_low_mm"][0, spin:].mean(0)
            pk_p = sim_p["q_peak_mm"][0, spin:].mean(0)

            exp_lo_chg = 100.0 * ((lo_p @ area) - (lo_b @ area)) / max((lo_b @ area), 1e-6)
            exp_pk_red = -100.0 * ((pk_p @ area) - (pk_b @ area)) / max((pk_b @ area), 1e-6)
            stress_rows.append({
                "slug": slug,
                "solution_id": sid,
                "strategy": sr["strategy"],
                "budget_musd": float(sr["budget_musd"]),
                "climate_regime": rname,
                "mean_precip_mm": round(float(Pr.mean() * 12.0), 1),
                "mean_pet_mm": round(float(PETr.mean() * 12.0), 1),
                "peak_reduction_pct": round(float(exp_pk_red), 2),
                "lowflow_change_pct": round(float(exp_lo_chg), 2),
                "remains_baseflow_safe": int(exp_lo_chg >= -1.00),
            })

    out_df = pd.DataFrame(stress_rows)
    out_df.to_csv(res_dir / "climate_stress_results.csv", index=False)

    # Export marginal CMIP6 SSP5-8.5 scenario effects for Stage 09 climate-robust MILP
    Ys = int(cfg["scenario_years"])
    spin = 2
    P_w, PET_w = P_585[-12 * (Ys + spin):], PET_585[-12 * (Ys + spin):]
    incs = np.array(cfg["portfolio_increments"], float)
    runs = [a0]
    meta = []
    for j in range(len(ids)):
        for d in incs:
            a = a0.copy()
            a[j] = min(0.95, a[j] + d)
            runs.append(a)
            meta.append((ids[j], float(d)))
    Ar = np.repeat(np.array(runs)[:, None, :], Ys + spin, axis=1)
    sc = hm.simulate(P_w, PET_w, Ar, smax, area, U, p_cal, K, A_pre=np.repeat(np.array(runs)[:, None, :], K, axis=1), keep=("q_low_mm", "q_peak_mm"))
    lo_c = sc["q_low_mm"][:, spin:].mean(1)
    pk_c = sc["q_peak_mm"][:, spin:].mean(1)
    exp_lo_c, exp_pk_c = lo_c @ area, pk_c @ area
    r_idx = np.arange(1, len(runs))
    cmip_eff = pd.DataFrame(meta, columns=["subbasin_id", "delta"]).assign(
        cmip6_d_q_peak_pct=100.0 * (exp_pk_c[r_idx] - exp_pk_c[0]) / max(exp_pk_c[0], 1e-9),
        cmip6_d_q_low_pct=100.0 * (exp_lo_c[r_idx] - exp_lo_c[0]) / max(exp_lo_c[0], 1e-9),
    )
    cmip_eff.to_csv(res_dir / "scenario_effects_cmip6.csv", index=False, float_format="%.6g")
    print(f"  [CMIP6] {slug}: wrote climate_stress_results.csv ({len(out_df)} rows) & scenario_effects_cmip6.csv")
    return out_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run CMIP6 AR6 stress tests across calibrated basins")
    ap.add_argument("--live-cmip6", action="store_true", help="Also query live Open-Meteo CMIP6 GCM daily endpoints")
    args = ap.parse_args()
    basins = [
        ("nzoia_lake_victoria", "config/nzoia_lake_victoria.yaml"),
        ("upper_tana_kenya", "config/upper_tana_kenya.yaml"),
        ("duero_spain", "config/duero_spain.yaml"),
        ("upper_magdalena_colombia", "config/upper_magdalena_colombia.yaml"),
    ]
    all_rows = []
    for slug, cpath in basins:
        if (C.ROOT / "results" / slug / "calibration_metrics.json").exists():
            all_rows.append(run_basin_stress_test(slug, C.ROOT / cpath, live_cmip6=args.live_cmip6))
    if all_rows:
        agg = pd.concat(all_rows, ignore_index=True)
        (C.OUT / "tables").mkdir(parents=True, exist_ok=True)
        agg.to_csv(C.OUT / "tables" / "climate_stress_summary.csv", index=False)
        print(f"  [CMIP6] Aggregated climate_stress_summary.csv ({len(agg)} rows)")
