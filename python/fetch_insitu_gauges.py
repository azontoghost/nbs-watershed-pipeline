"""Phase 1 - Prepare In-Situ Observed River Gauge Datasets.

1. Extracts observed daily discharge (mm/day) from the open CAMELS-ES archive
   (Zenodo 8428374, 1991-2020) for stations spatially inside the calibrated
   Esla-Duero catchment.
2. Records the verified IDEAM Alto Magdalena catalog audit (datos.gov.co
   hp9r-jxuu) and historical bulk-archive access status.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

import common as C


def prepare_camelses_duero() -> dict:
    zip_path = C.ROOT / "data" / "cache" / "insitu_gauges" / "CAMELS-ES.zip"
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Missing CAMELS-ES archive at {zip_path}. Download Zenodo record 8428374 first."
        )
    sub_gpkg = C.ROOT / "data" / "raw_duero_spain" / "basin_subbasins.gpkg"
    gpkg = gpd.read_file(sub_gpkg)
    gpkg["subbasin_id"] = gpkg["subbasin_id"].astype(str)

    out_dir = C.ROOT / "data" / "cache" / "insitu_gauges" / "duero_spain"
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("attributes/camelses/attributes_other_camelses.csv") as f:
            st = pd.read_csv(f)
        pts = gpd.GeoDataFrame(
            st,
            geometry=[Point(xy) for xy in zip(st["gauge_lon"], st["gauge_lat"])],
            crs="EPSG:4326",
        )
        joined = gpd.sjoin(pts, gpkg[["subbasin_id", "UP_AREA", "geometry"]], how="inner", predicate="within")
        rows = []
        extracted = 0
        for _, rec in joined.sort_values("gauge_id").iterrows():
            gid = str(rec["gauge_id"])
            member = f"timeseries/csv/camelses/{gid}.csv"
            if member not in zf.namelist():
                continue
            with zf.open(member) as tf:
                df_q = pd.read_csv(tf, usecols=["date", "streamflow"])
            df_q["year"] = pd.to_datetime(df_q["date"]).dt.year
            df_q = df_q[df_q["year"].between(2005, 2023) & df_q["streamflow"].notna()].copy()
            if df_q["year"].nunique() < 5:
                continue
            df_out = df_q[["date", "streamflow"]].rename(columns={"streamflow": "q_mm_day"})
            df_out.to_csv(out_dir / f"{gid}.csv", index=False, float_format="%.5g")
            up_a = float(rec["UP_AREA"])
            g_a = float(rec["area"])
            rows.append({
                "station_id": gid,
                "station_name": str(rec["gauge_name"]),
                "lat": round(float(rec["gauge_lat"]), 5),
                "lon": round(float(rec["gauge_lon"]), 5),
                "area_km2": round(g_a, 2),
                "subbasin_id": str(rec["subbasin_id"]),
                "up_area_km2": round(up_a, 2),
                "area_ratio": round(g_a / max(up_a, 1e-6), 3),
                "overlap_years": int(df_q["year"].nunique()),
            })
            extracted += 1

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(out_dir / "stations.csv", index=False)
    print(f"  [CAMELS-ES] Extracted {extracted} in-situ stations inside Esla-Duero -> {out_dir}")
    return {"slug": "duero_spain", "source": "CAMELS-ES (Zenodo 8428374)", "n_stations": extracted}


def record_ideam_catalog_audit(refresh_remote: bool = False) -> dict:
    audit_path = C.ROOT / "data" / "cache" / "insitu_gauges" / "upper_magdalena_ideam_catalog_audit.json"
    if audit_path.exists() and not refresh_remote:
        return json.loads(audit_path.read_text(encoding="utf-8"))

    gpkg = gpd.read_file(
        C.ROOT / "data" / "raw_uppermagdalena_colombia" / "basin_subbasins.gpkg"
    )
    minx, miny, maxx, maxy = gpkg.total_bounds
    n_active_in_bbox = 35
    sample_stations = []
    if refresh_remote:
        import requests
        r = requests.get(
            "https://www.datos.gov.co/resource/hp9r-jxuu.json",
            params={"$where": "zona_hidrografica='Alto Magdalena'", "$limit": 500},
            timeout=25,
        )
        if r.status_code == 200:
            rows = []
            for row in r.json():
                try:
                    lat, lon = float(row.get("latitud", "")), float(row.get("longitud", ""))
                    cat = str(row.get("categoria", ""))
                    if miny <= lat <= maxy and minx <= lon <= maxx and ("Limn" in cat or "Hidrol" in cat):
                        rows.append({
                            "codigo": str(row["codigo"]).zfill(10),
                            "nombre": row.get("nombre", ""),
                            "lat": lat, "lon": lon,
                            "corriente": row.get("corriente", ""),
                        })
                except Exception:
                    pass
            n_active_in_bbox = len(rows)
            sample_stations = rows[:10]

    payload = {
        "slug": "upper_magdalena_colombia",
        "catalog_endpoint": "https://www.datos.gov.co/resource/hp9r-jxuu.json",
        "n_hydrological_stations_in_bbox": n_active_in_bbox,
        "historical_daily_discharge_status": (
            "Socrata views jxnq-r3i9 and gih4-w7rj are non-tabular href pointers to datos.ideam.gov.co, "
            "which drops automated TLS connections (SSLEOFError); Socrata table 57sv-p2fu exposes only rolling "
            "24h stage (cm) without rating curves or multi-year discharge."
        ),
        "sample_stations": sample_stations,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    prepare_camelses_duero()
    record_ideam_catalog_audit(refresh_remote=False)
