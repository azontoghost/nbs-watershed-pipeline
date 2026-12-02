"""Phase 3B & Extended In-Situ Gauge Validation + Budyko Water-Balance Audit.

Supports:
  1. Direct validation against open/local GRDC, Caravan/CAMELS-ES (mm/day), or
     m3/s station CSV files matched spatially to basin sub-basins. Exports both
     summary metrics and paired annual station-year records.
  2. Transparent basin-level GloFAS v4 reanalysis & Fu-Budyko water-balance audit
     (runoff ratio Q/P, evaporative index AET/P vs. Fu-Budyko curve, aridity index).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

import common as C


def _hydro_stats(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(obs) & np.isfinite(sim) & (obs > 0) & (sim > 0)
    o, s = obs[ok], sim[ok]
    if len(o) < 5:
        return {
            "n_obs": int(len(o)),
            "kge": float("nan"), "nse": float("nan"), "r2": float("nan"),
            "pbias_pct": float("nan"), "q10_bias_pct": float("nan"),
        }
    r = float(np.corrcoef(o, s)[0, 1]) if np.std(o) > 0 and np.std(s) > 0 else 0.0
    alpha = float(np.std(s) / max(np.std(o), 1e-9))
    beta = float(np.mean(s) / max(np.mean(o), 1e-9))
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    nse = 1.0 - float(np.sum((o - s) ** 2)) / max(float(np.sum((o - np.mean(o)) ** 2)), 1e-9)
    pbias = 100.0 * float(np.sum(s - o) / max(np.sum(o), 1e-9))
    q10_bias = 100.0 * float(np.percentile(s, 10) - np.percentile(o, 10)) / max(float(np.percentile(o, 10)), 1e-9)
    return {
        "n_obs": int(len(o)),
        "kge": round(kge, 3),
        "nse": round(nse, 3),
        "r2": round(r ** 2, 3),
        "pbias_pct": round(pbias, 2),
        "q10_bias_pct": round(q10_bias, 2),
    }


def _raw_dir_for_slug(slug: str) -> Path:
    man = C.ROOT / "results" / slug / "ingestion_manifest.json"
    if man.exists():
        bid = json.loads(man.read_text(encoding="utf-8")).get("basin_id", "").lower()
        if bid and (C.ROOT / "data" / f"raw_{bid}").exists():
            return C.ROOT / "data" / f"raw_{bid}"
    cand = C.ROOT / "data" / f"raw_{slug}"
    return cand if cand.exists() else C.RAW


def validate_custom_gauge_dir(slug: str, gauge_dir: Path, write_tables: bool = True) -> dict:
    """Validate observed station CSV/CAMELS records against Simulator and GloFAS v4."""
    raw_dir = _raw_dir_for_slug(slug)
    res_dir = C.ROOT / "results" / slug
    gpkg = gpd.read_file(raw_dir / "basin_subbasins.gpkg")
    gpkg["subbasin_id"] = gpkg["subbasin_id"].astype(str)
    sub_yr = pd.read_csv(res_dir / "subbasin_year_panel.csv", dtype={"subbasin_id": str})

    meta_path = gauge_dir / "stations.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Expected station metadata table at {meta_path} with columns [station_id, lat, lon, area_km2]"
        )
    meta = pd.read_csv(meta_path, dtype={"station_id": str})
    keep_meta = [c for c in meta.columns if c not in ("subbasin_id", "up_area_km2", "area_ratio")]
    pts = gpd.GeoDataFrame(meta[keep_meta], geometry=[Point(xy) for xy in zip(meta["lon"], meta["lat"])], crs="EPSG:4326")
    joined = gpd.sjoin(pts, gpkg[["subbasin_id", "UP_AREA", "geometry"]], how="inner", predicate="within")
    joined["subbasin_id"] = joined["subbasin_id"].astype(str)
    if joined.empty:
        return {"slug": slug, "status": "no_overlapping_station", "n_stations": 0}

    paired_rows = []
    station_rows = []
    for _, st in joined.iterrows():
        sid = str(st["station_id"])
        qfile = gauge_dir / f"{sid}.csv"
        if not qfile.exists():
            continue
        qdf = pd.read_csv(qfile)
        qdf["date"] = pd.to_datetime(qdf["date"])
        qdf["year"] = qdf["date"].dt.year
        qdf["month"] = qdf["date"].dt.month

        up_a = float(st["UP_AREA"])
        area_km2 = float(st.get("area_km2", up_a))
        area_ratio = area_km2 / max(up_a, 1e-6)

        if "q_mm_day" in qdf.columns:
            qdf["q_mm"] = pd.to_numeric(qdf["q_mm_day"], errors="coerce")
        elif "streamflow" in qdf.columns:
            qdf["q_mm"] = pd.to_numeric(qdf["streamflow"], errors="coerce")
        else:
            qcol = "q_m3s" if "q_m3s" in qdf.columns else "discharge_m3s"
            qdf["q_mm"] = pd.to_numeric(qdf[qcol], errors="coerce") * 86.4 / max(area_km2, 1.0)

        qdf = qdf.dropna(subset=["q_mm"])
        m = qdf.groupby(["year", "month"], as_index=False).agg(q_mm=("q_mm", "sum"), n_days=("q_mm", "count"))
        m = m[m["n_days"] >= 25]

        ann_rows = []
        for yr, grp in m.groupby("year"):
            if len(grp) == 12:
                mv = grp.sort_values("month")["q_mm"].to_numpy()
                roll3 = (mv[:-2] + mv[1:-1] + mv[2:]) / 3.0
                ann_rows.append({
                    "slug": slug,
                    "station_id": sid,
                    "station_name": str(st.get("station_name", sid)),
                    "subbasin_id": str(st["subbasin_id"]),
                    "area_km2": round(area_km2, 2),
                    "up_area_km2": round(up_a, 2),
                    "area_ratio": round(area_ratio, 3),
                    "scale_matched": bool(0.25 <= area_ratio <= 4.0),
                    "year": int(yr),
                    "insitu_lo_mm": float(np.min(roll3)),
                    "insitu_pk_mm": float(np.max(mv)),
                })
        if not ann_rows:
            continue
        adf = pd.DataFrame(ann_rows).merge(
            sub_yr[["subbasin_id", "year", "q_low_mm", "q_peak_mm", "q_low_obs_mm", "q_peak_obs_mm"]],
            on=["subbasin_id", "year"],
            how="inner",
        )
        if adf.empty:
            continue
        paired_rows.append(adf)
        s_lo = _hydro_stats(adf["insitu_lo_mm"].to_numpy(), adf["q_low_mm"].to_numpy())
        s_pk = _hydro_stats(adf["insitu_pk_mm"].to_numpy(), adf["q_peak_mm"].to_numpy())
        g_lo = _hydro_stats(adf["insitu_lo_mm"].to_numpy(), adf["q_low_obs_mm"].to_numpy())
        g_pk = _hydro_stats(adf["insitu_pk_mm"].to_numpy(), adf["q_peak_obs_mm"].to_numpy())
        station_rows.append({
            "slug": slug,
            "station_id": sid,
            "station_name": str(st.get("station_name", sid)),
            "subbasin_id": str(st["subbasin_id"]),
            "area_km2": round(area_km2, 2),
            "up_area_km2": round(up_a, 2),
            "area_ratio": round(area_ratio, 3),
            "scale_matched": bool(0.25 <= area_ratio <= 4.0),
            "n_years": int(len(adf)),
            "sim_low_kge": s_lo["kge"],
            "sim_low_nse": s_lo["nse"],
            "sim_low_r2": s_lo["r2"],
            "sim_low_pbias_pct": s_lo["pbias_pct"],
            "sim_low_q10_bias_pct": s_lo["q10_bias_pct"],
            "sim_peak_kge": s_pk["kge"],
            "sim_peak_nse": s_pk["nse"],
            "sim_peak_r2": s_pk["r2"],
            "sim_peak_pbias_pct": s_pk["pbias_pct"],
            "glofas_low_kge": g_lo["kge"],
            "glofas_low_r2": g_lo["r2"],
            "glofas_peak_kge": g_pk["kge"],
            "glofas_peak_r2": g_pk["r2"],
        })

    if not paired_rows:
        return {"slug": slug, "status": "no_matching_series", "n_stations": 0}

    all_p = pd.concat(paired_rows, ignore_index=True)
    sm_p = all_p[all_p["scale_matched"]].copy()
    eval_p = sm_p if len(sm_p) >= 15 else all_p

    pooled_all = {
        "n_stations": len(station_rows),
        "n_station_years": int(len(all_p)),
        "sim_vs_insitu_low": _hydro_stats(all_p["insitu_lo_mm"].to_numpy(), all_p["q_low_mm"].to_numpy()),
        "sim_vs_insitu_peak": _hydro_stats(all_p["insitu_pk_mm"].to_numpy(), all_p["q_peak_mm"].to_numpy()),
        "glofas_vs_insitu_low": _hydro_stats(all_p["insitu_lo_mm"].to_numpy(), all_p["q_low_obs_mm"].to_numpy()),
        "glofas_vs_insitu_peak": _hydro_stats(all_p["insitu_pk_mm"].to_numpy(), all_p["q_peak_obs_mm"].to_numpy()),
    }
    pooled_matched = {
        "n_stations": int(sm_p["station_id"].nunique()) if not sm_p.empty else 0,
        "n_station_years": int(len(eval_p)),
        "sim_vs_insitu_low": _hydro_stats(eval_p["insitu_lo_mm"].to_numpy(), eval_p["q_low_mm"].to_numpy()),
        "sim_vs_insitu_peak": _hydro_stats(eval_p["insitu_pk_mm"].to_numpy(), eval_p["q_peak_mm"].to_numpy()),
        "glofas_vs_insitu_low": _hydro_stats(eval_p["insitu_lo_mm"].to_numpy(), eval_p["q_low_obs_mm"].to_numpy()),
        "glofas_vs_insitu_peak": _hydro_stats(eval_p["insitu_pk_mm"].to_numpy(), eval_p["q_peak_obs_mm"].to_numpy()),
    }

    st_df = pd.DataFrame(station_rows)
    sm_st_df = st_df[st_df["scale_matched"]]
    station_medians = {
        "all_sim_low_kge_med": round(float(st_df["sim_low_kge"].median()), 3),
        "all_sim_low_r2_med": round(float(st_df["sim_low_r2"].median()), 3),
        "all_sim_peak_r2_med": round(float(st_df["sim_peak_r2"].median()), 3),
        "all_glofas_low_kge_med": round(float(st_df["glofas_low_kge"].median()), 3),
        "matched_sim_low_kge_med": round(float(sm_st_df["sim_low_kge"].median()), 3) if not sm_st_df.empty else float("nan"),
        "matched_sim_low_r2_med": round(float(sm_st_df["sim_low_r2"].median()), 3) if not sm_st_df.empty else float("nan"),
        "matched_glofas_low_kge_med": round(float(sm_st_df["glofas_low_kge"].median()), 3) if not sm_st_df.empty else float("nan"),
        "matched_glofas_peak_r2_med": round(float(sm_st_df["glofas_peak_r2"].median()), 3) if not sm_st_df.empty else float("nan"),
    }

    payload = {
        "slug": slug,
        "status": "validated_against_insitu_csv",
        "n_stations_all": len(station_rows),
        "n_stations_scale_matched": pooled_matched["n_stations"],
        "station_medians": station_medians,
        "scale_matched_pooled": pooled_matched,
        "all_stations_pooled": pooled_all,
        "stations": station_rows,
    }

    if write_tables:
        out_dir = C.OUT / "tables"
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(station_rows).to_csv(out_dir / "insitu_gauge_validation.csv", index=False)
        all_p.to_csv(out_dir / "insitu_gauge_paired_annual.csv", index=False, float_format="%.5g")
        (out_dir / "insitu_gauge_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"  [IN-SITU] {slug}: {len(station_rows)} total stations ({pooled_matched['n_stations']} scale-matched) -> "
            f"Sim vs Obs KGE(low={pooled_matched['sim_vs_insitu_low']['kge']}, peak={pooled_matched['sim_vs_insitu_peak']['kge']}); "
            f"GloFAS vs Obs KGE(low={pooled_matched['glofas_vs_insitu_low']['kge']}, peak={pooled_matched['glofas_vs_insitu_peak']['kge']})"
        )
    return payload


def audit_water_balance_closure(basins: list[str]) -> dict:
    """Compute Fu-Budyko water-balance consistency and integrate cached in-situ validations."""
    rows = []
    insitu_results = {}
    for slug in basins:
        res_dir = C.ROOT / "results" / slug
        if not (res_dir / "calibration_metrics.json").exists():
            continue
        cm = json.loads((res_dir / "calibration_metrics.json").read_text(encoding="utf-8"))
        man = json.loads((res_dir / "ingestion_manifest.json").read_text(encoding="utf-8"))
        sub_yr = pd.read_csv(res_dir / "subbasin_year_panel.csv", dtype={"subbasin_id": str})

        mean_p = float(sub_yr["precip_mm"].mean())
        mean_pet = float(sub_yr["pet_mm"].mean())
        mean_aet = float(sub_yr["aet_mm"].mean())
        ai = mean_pet / max(mean_p, 1.0)
        ei = mean_aet / max(mean_p, 1.0)
        omega = 2.6
        budyko_ei = 1.0 + ai - (1.0 + ai ** omega) ** (1.0 / omega)
        ei_gap = ei - budyko_ei

        g_dir = C.ROOT / "data" / "cache" / "insitu_gauges" / slug
        if (g_dir / "stations.csv").exists():
            iv = validate_custom_gauge_dir(slug, g_dir, write_tables=True)
            insitu_results[slug] = iv
            sm = iv["scale_matched_pooled"]
            insitu_status = (
                f"CAMELS-ES validated ({iv['n_stations_all']} stations, {sm['n_stations']} scale-matched): "
                f"Sim KGE={sm['sim_vs_insitu_low']['kge']}/{sm['sim_vs_insitu_peak']['kge']}; "
                f"GloFAS KGE={sm['glofas_vs_insitu_low']['kge']}/{sm['glofas_vs_insitu_peak']['kge']}"
            )
        else:
            insitu_status = "Open local/GRDC/Caravan station hook ready; benchmarked against GloFAS v4 & Budyko closure"

        rows.append({
            "slug": slug,
            "basin_name": man.get("basin_name", slug),
            "n_glofas_reaches": int(cm["n_gauged_subbasins"]),
            "n_glofas_gauge_years": int(cm["n_gauge_years"]),
            "kge_low_glofas": round(float(cm["q_low"]["kge"]), 3),
            "kge_peak_glofas": round(float(cm["q_peak"]["kge"]), 3),
            "aridity_index": round(ai, 3),
            "actual_evap_index": round(ei, 3),
            "budyko_fu_ei": round(budyko_ei, 3),
            "budyko_residual": round(ei_gap, 3),
            "insitu_status": insitu_status,
        })

    df = pd.DataFrame(rows)
    out_dir = C.OUT / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "gauge_validation_summary.csv", index=False)
    payload = {"basins": rows, "insitu_validated": insitu_results}
    (out_dir / "gauge_validation_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [GAUGE AUDIT] Audited {len(df)} basins -> outputs/tables/gauge_validation_summary.csv")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate GloFAS and Simulator against in-situ stations or Budyko closure")
    ap.add_argument("--basin", default=None, help="Basin snapshot slug for --gauge-dir")
    ap.add_argument("--gauge-dir", default=None, help="Directory with stations.csv and <station_id>.csv")
    args = ap.parse_args()
    if args.basin and args.gauge_dir:
        res = validate_custom_gauge_dir(args.basin, Path(args.gauge_dir))
        print(json.dumps(res, indent=2))
    else:
        audit_water_balance_closure(["nzoia_lake_victoria", "upper_tana_kenya", "duero_spain", "upper_magdalena_colombia"])
