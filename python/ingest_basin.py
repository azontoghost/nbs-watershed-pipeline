"""Real-world open geospatial & hydro-climatic ingestion for the NbS Watershed Pipeline.

Downloads and harmonizes 100% real open datasets into data/raw/ matching config/contracts.json:
  1. HydroSHEDS HydroBASINS Level 8 (sub-basin polygons & drainage topology)
  2. Copernicus DEM via Open-Meteo Elevation API (elevation, finite-diff slope, TWI)
  3. ISRIC SoilGrids 2.0 VRTs via GDAL/vsicurl (clay %, SOC g/kg, soil water storage Smax)
  4. ERA5-Land daily climate via Open-Meteo Archive API (precip_mm, pet_mm, 2005-2023)
  5. Copernicus GloFAS v4 daily discharge via Open-Meteo Flood API (q_low_obs_mm, q_peak_obs_mm)
  6. Microsoft Planetary Computer Sentinel-2 10m LULC (2017-2023) + MODIS 250m NDVI (2005-2023)
"""
from __future__ import annotations

import json
import shutil
import time
import calendar
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from shapely.geometry import Point

import common as C

CONTINENT_HYBAS = {
    "af": ("hybas_af_lev08_v1c.zip", "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_af_lev08_v1c.zip"),
    "eu": ("hybas_eu_lev08_v1c.zip", "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_eu_lev08_v1c.zip"),
    "as": ("hybas_as_lev08_v1c.zip", "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_as_lev08_v1c.zip"),
    "sa": ("hybas_sa_lev08_v1c.zip", "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_sa_lev08_v1c.zip"),
    "na": ("hybas_na_lev08_v1c.zip", "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_na_lev08_v1c.zip"),
    "au": ("hybas_au_lev08_v1c.zip", "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_au_lev08_v1c.zip"),
}


def _infer_continent(lat: float, lon: float) -> str:
    """Roughly infer HydroBASINS continent code from outlet coordinates."""
    if lon < -30.0:
        return "sa" if lat < 13.0 else "na"
    if lon >= 110.0 and lat < -10.0:
        return "au"
    if -15.0 <= lon <= 60.0 and lat >= 35.0:
        return "eu"
    if lon >= 55.0 and lat >= 5.0:
        return "as"
    return "af"


def _infer_utm_epsg(lat: float, lon: float) -> str:
    """Infer UTM WGS84 EPSG code from outlet latitude and longitude."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


PRESETS = {
    "Nzoia_LakeVictoria": {
        "basin_name": "Nzoia River Basin (Lake Victoria-Nile, Kenya)",
        "continent": "af",
        "outlet_lat": 0.12,
        "outlet_lon": 34.08,
        "crs_projected": "EPSG:32636",
        "hybas_zip": "hybas_af_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_af_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
    "UpperTana_Kenya": {
        "basin_name": "Upper Tana River Basin (Kenya)",
        "continent": "af",
        "outlet_lat": -0.0346,
        "outlet_lon": 38.8604,
        "crs_projected": "EPSG:32737",
        "hybas_zip": "hybas_af_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_af_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
    "GreatRuaha_Tanzania": {
        "basin_name": "Great Ruaha River Basin (Rufiji, Tanzania)",
        "continent": "af",
        "outlet_lat": -6.9466,
        "outlet_lon": 35.4863,
        "crs_projected": "EPSG:32736",
        "hybas_zip": "hybas_af_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_af_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
    "Guadalquivir_Spain": {
        "basin_name": "Guadalquivir River Basin (Cordoba, Spain)",
        "continent": "eu",
        "outlet_lat": 37.9364,
        "outlet_lon": -4.7314,
        "crs_projected": "EPSG:32630",
        "hybas_zip": "hybas_eu_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_eu_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
    "Duero_Spain": {
        "basin_name": "Esla-Duero River Basin (Castilla-Leon, Spain)",
        "continent": "eu",
        "outlet_lat": 41.7270,
        "outlet_lon": -6.0271,
        "crs_projected": "EPSG:32630",
        "hybas_zip": "hybas_eu_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_eu_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
    "Minho_Iberia": {
        "basin_name": "Minho River Basin (Galicia-North Portugal)",
        "continent": "eu",
        "outlet_lat": 42.1291,
        "outlet_lon": -8.3760,
        "crs_projected": "EPSG:32629",
        "hybas_zip": "hybas_eu_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_eu_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
    "UpperMagdalena_Colombia": {
        "basin_name": "Upper Magdalena River Basin (Andean Colombia)",
        "continent": "sa",
        "outlet_lat": 3.3792,
        "outlet_lon": -75.3250,
        "crs_projected": "EPSG:32618",
        "hybas_zip": "hybas_sa_lev08_v1c.zip",
        "hybas_url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_sa_lev08_v1c.zip",
        "first_year": 2005,
        "last_year": 2023,
    },
}


def _http_get_json(url: str, params: dict | None = None, timeout: int = 45, retries: int = 6):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                wait = float(ra) + 2.0 if ra and ra.isdigit() else 65.0
                print(f"    HTTP 429 rate limit from {url.split('?')[0]}; waiting {wait:.0f}s for window reset...")
                time.sleep(wait)
                continue
            if r.status_code in (500, 502, 503, 504):
                wait = 3.0 * (2 ** attempt)
                print(f"    HTTP {r.status_code} from {url.split('?')[0]}; retrying in {wait:.0f}s...")
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:250]}")
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            wait = 3.0 * (2 ** attempt)
            print(f"    Network error ({type(e).__name__}); retrying in {wait:.0f}s...")
            time.sleep(wait)
    raise RuntimeError(f"Exhausted retries for {url}")


def ensure_hydrobasins(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  [cache hit] {dest.relative_to(C.ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url} -> {dest.relative_to(C.ROOT)} ...")
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"  downloaded {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def extract_basin_polygons(zip_path: Path, outlet_lat: float, outlet_lon: float, crs_proj: str, bbox_pad: float = 3.5) -> gpd.GeoDataFrame:
    print(f"  reading HydroBASINS Level 8 polygons around ({outlet_lat:.3f}, {outlet_lon:.3f})...")
    # Bounding box filter speeds up shapefile reading enormously (within +/- bbox_pad deg of outlet)
    bbox = (outlet_lon - bbox_pad, outlet_lat - bbox_pad, outlet_lon + bbox_pad, outlet_lat + bbox_pad)
    gdf = gpd.read_file(f"zip://{zip_path}", bbox=bbox)
    if gdf.empty:
        raise ValueError(f"No HydroBASINS polygons found near ({outlet_lat}, {outlet_lon})")

    pt = Point(outlet_lon, outlet_lat)
    non_lake = gdf[gdf["LAKE"] == 0] if "LAKE" in gdf.columns else gdf
    hits = non_lake[non_lake.contains(pt)]
    if hits.empty:
        # fallback: nearest non-lake polygon within 0.25 deg
        dists = non_lake.geometry.distance(pt)
        best_idx = dists.idxmin()
        if dists.loc[best_idx] > 0.25:
            raise ValueError(f"Outlet point ({outlet_lat}, {outlet_lon}) is >0.25 deg from nearest HydroBASINS polygon")
        outlet_row = non_lake.loc[best_idx]
    else:
        outlet_row = hits.sort_values("UP_AREA", ascending=False).iloc[0]

    outlet_id = int(outlet_row["HYBAS_ID"])
    children = defaultdict(list)
    for idx, row in gdf.iterrows():
        children[int(row["NEXT_DOWN"])].append(int(row["HYBAS_ID"]))

    keep_ids = set()
    q = deque([outlet_id])
    while q:
        cur = q.popleft()
        if cur in keep_ids:
            continue
        keep_ids.add(cur)
        for ch in children.get(cur, []):
            q.append(ch)

    basin = gdf[gdf["HYBAS_ID"].isin(keep_ids)].copy()
    basin["subbasin_id"] = basin["HYBAS_ID"].astype("int64").astype(str)
    basin["downstream_id"] = np.where(
        basin["HYBAS_ID"].astype("int64") == outlet_id,
        "SINK",
        basin["NEXT_DOWN"].astype("int64").astype(str),
    )
    # Reproject for exact area in km2
    proj_gdf = basin.to_crs(crs_proj)
    basin["area_km2"] = proj_gdf.geometry.area / 1e6
    rep_pts = basin.geometry.representative_point()
    basin["rep_lon"] = rep_pts.x
    basin["rep_lat"] = rep_pts.y
    print(f"  extracted {len(basin)} sub-basins | outlet={outlet_id} | total area={basin['area_km2'].sum():,.1f} km2")
    return basin.reset_index(drop=True)


def fetch_terrain(basin: gpd.GeoDataFrame) -> pd.DataFrame:
    print("  fetching Copernicus DEM elevations & computing slope/TWI via Open-Meteo Elevation...")
    d = 0.015  # ~1.67 km finite difference stencil
    lats, lons = [], []
    for _, row in basin.iterrows():
        la, lo = float(row["rep_lat"]), float(row["rep_lon"])
        lats.extend([la, la + d, la - d, la, la])
        lons.extend([lo, lo, lo, lo + d, lo - d])

    elevs = []
    for i in range(0, len(lats), 100):
        j = min(i + 100, len(lats))
        data = _http_get_json(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude": ",".join(f"{x:.5f}" for x in lats[i:j]),
                "longitude": ",".join(f"{x:.5f}" for x in lons[i:j]),
            },
        )
        elevs.extend(data["elevation"])
        time.sleep(0.15)

    elevs = np.asarray(elevs, float).reshape(len(basin), 5)
    z0, zN, zS, zE, zW = elevs[:, 0], elevs[:, 1], elevs[:, 2], elevs[:, 3], elevs[:, 4]
    lat_r = np.radians(basin["rep_lat"].to_numpy())
    dz_dy = (zN - zS) / (2.0 * d * 111132.0)
    dz_dx = (zE - zW) / (2.0 * d * 111320.0 * np.cos(lat_r))
    slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    slope_deg = np.clip(np.degrees(slope_rad), 0.25, 45.0)
    area_m2 = basin["area_km2"].to_numpy() * 1e6
    contour_m = np.maximum(np.sqrt(area_m2), 100.0)
    twi = np.log((area_m2 / contour_m) / np.maximum(np.tan(slope_rad), 0.005))

    # Elevation terciles -> physiographic region_id
    q33, q67 = np.nanpercentile(z0, [33.3, 66.7])
    region = np.where(z0 >= q67, "Highland", np.where(z0 >= q33, "Midland", "Lowland"))
    return pd.DataFrame({
        "subbasin_id": basin["subbasin_id"],
        "elev_m": z0,
        "mean_slope_deg": slope_deg,
        "mean_twi": twi,
        "region_id": region,
    })


def fetch_soilgrids(basin: gpd.GeoDataFrame) -> tuple[pd.DataFrame, str]:
    print("  sampling ISRIC SoilGrids 2.0 (clay_0-5cm_mean & soc_0-5cm_mean VRT)...")
    lons = basin["rep_lon"].to_numpy()
    lats = basin["rep_lat"].to_numpy()

    def _sample_vrt(url: str) -> np.ndarray:
        for attempt in range(3):
            try:
                with rasterio.Env(GDAL_HTTP_TIMEOUT="90", GDAL_HTTP_MAX_RETRY="4", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                    with rasterio.open(f"/vsicurl/{url}") as src:
                        tr = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                        xs, ys = tr.transform(lons, lats)
                        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype=float)
                        if src.nodata is not None:
                            vals = np.where(vals == src.nodata, np.nan, vals)
                        vals = np.where(vals <= 0, np.nan, vals)
                        return vals
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"    SoilGrids retry {attempt + 1}/3 ({exc})...")
                time.sleep(3.0)

    try:
        clay_raw = _sample_vrt("https://files.isric.org/soilgrids/latest/data/clay/clay_0-5cm_mean.vrt")
        soc_raw = _sample_vrt("https://files.isric.org/soilgrids/latest/data/soc/soc_0-5cm_mean.vrt")
        clay_pct = np.clip(clay_raw / 10.0, 5.0, 75.0)   # g/kg -> %
        soc_gkg = np.clip(soc_raw / 10.0, 2.0, 120.0)     # dg/kg -> g/kg
        if np.isnan(clay_pct).all() or np.isnan(soc_gkg).all():
            raise RuntimeError("SoilGrids returned all nodata")
        clay_pct = np.where(np.isnan(clay_pct), np.nanmedian(clay_pct), clay_pct)
        soc_gkg = np.where(np.isnan(soc_gkg), np.nanmedian(soc_gkg), soc_gkg)
        source_status = "ISRIC SoilGrids 2.0 250m VRT (live sampled)"
    except Exception as e:
        raise RuntimeError(f"SoilGrids VRT sampling failed: {e}")

    smax = np.clip(80.0 + 3.5 * clay_pct, 60.0, 300.0)
    print(f"    SoilGrids mean clay={clay_pct.mean():.1f}%, SOC={soc_gkg.mean():.1f} g/kg, Smax={smax.mean():.1f} mm")
    return pd.DataFrame({
        "subbasin_id": basin["subbasin_id"],
        "soil_smax_mm": smax,
        "soc_gkg": soc_gkg,
        "clay_pct": clay_pct,
    }), source_status


def fetch_climate_era5(basin: gpd.GeoDataFrame, y0: int, y1: int, cache_dir: Path | None = None) -> pd.DataFrame:
    print(f"  fetching ERA5-Land daily precip & FAO-ET0 ({y0}-{y1}) via Open-Meteo Archive...")
    part_path = cache_dir / "climate_monthly_partial.csv" if cache_dir else None
    rows = []
    done_sbs: set[str] = set()
    if part_path and part_path.exists():
        prev_df = pd.read_csv(part_path, dtype={"subbasin_id": str})
        rows.append(prev_df)
        done_sbs = set(prev_df["subbasin_id"].unique())
        print(f"    [resuming] {len(done_sbs)}/{len(basin)} sub-basins already cached")

    rem = basin[~basin["subbasin_id"].isin(done_sbs)].reset_index(drop=True)
    batch = 2
    n_batches = (len(rem) + batch - 1) // batch
    for i in range(0, len(rem), batch):
        sub = rem.iloc[i:i + batch]
        data = _http_get_json(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": ",".join(f"{x:.4f}" for x in sub["rep_lat"]),
                "longitude": ",".join(f"{x:.4f}" for x in sub["rep_lon"]),
                "start_date": f"{y0}-01-01",
                "end_date": f"{y1}-12-31",
                "daily": "precipitation_sum,et0_fao_evapotranspiration",
                "timezone": "GMT",
            },
            timeout=120,
            retries=7,
        )
        if isinstance(data, dict):
            data = [data]
        for sb_id, item in zip(sub["subbasin_id"], data):
            d = item["daily"]
            df_d = pd.DataFrame({
                "date": pd.to_datetime(d["time"]),
                "precip_mm": pd.to_numeric(d["precipitation_sum"], errors="coerce"),
                "pet_mm": pd.to_numeric(d["et0_fao_evapotranspiration"], errors="coerce"),
            })
            df_d["year"] = df_d["date"].dt.year
            df_d["month"] = df_d["date"].dt.month
            m = df_d.groupby(["year", "month"], as_index=False).agg(
                precip_mm=("precip_mm", "sum"),
                pet_mm=("pet_mm", "sum"),
            )
            m["subbasin_id"] = sb_id
            m["precip_mm"] = m["precip_mm"].clip(lower=0.0)
            m["pet_mm"] = m["pet_mm"].clip(lower=5.0)
            rows.append(m[["subbasin_id", "year", "month", "precip_mm", "pet_mm"]])
        if part_path and rows:
            pd.concat(rows, ignore_index=True).to_csv(part_path, index=False, float_format="%.6g")
        bnum = i // batch + 1
        print(f"    climate batch {bnum}/{n_batches} OK", flush=True)
        if bnum < n_batches:
            time.sleep(5.0)
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["subbasin_id", "year", "month"]).reset_index(drop=True)


def fetch_glofas_discharge(basin: gpd.GeoDataFrame, clim_df: pd.DataFrame, y0: int, y1: int,
                           outlet_lat: float, outlet_lon: float) -> tuple[pd.DataFrame, dict]:
    print(f"  fetching Copernicus GloFAS v4 daily river discharge ({y0}-{y1}) at downstream pour points...")
    ids = list(basin["subbasin_id"])
    U = C.upstream_matrix(ids, list(basin["downstream_id"]))
    area_arr = basin["area_km2"].to_numpy()
    up_area_vec = U @ area_arr
    up_area_map = dict(zip(ids, up_area_vec))

    ann_p = clim_df.groupby("subbasin_id", as_index=False)[["precip_mm", "pet_mm"]].sum()
    n_yrs = y1 - y0 + 1
    ann_p["mean_ann_p"] = ann_p["precip_mm"] / n_yrs
    ann_p["mean_ann_pet"] = ann_p["pet_mm"] / n_yrs
    ann_idx = ann_p.set_index("subbasin_id")
    p_vec = np.array([float(ann_idx.loc[s, "mean_ann_p"]) for s in ids])
    pet_vec = np.array([float(ann_idx.loc[s, "mean_ann_pet"]) for s in ids])
    up_p_vec = (U @ (area_arr * p_vec)) / up_area_vec
    up_pet_vec = (U @ (area_arr * pet_vec)) / up_area_vec
    up_p_map = dict(zip(ids, up_p_vec))
    # Climate-aware Budyko runoff-ratio floor so humid basins reject un-snapped off-channel pixels
    min_rr_map = {}
    for s, up_p_val, up_pet_val in zip(ids, up_p_vec, up_pet_vec):
        ai = up_pet_val / max(up_p_val, 200.0)
        budyko_q = max(0.0, 1.0 - (1.0 + ai - (1.0 + ai ** 2.6) ** (1.0 / 2.6)))
        min_rr_map[s] = max(0.04, 0.35 * budyko_q)

    # Downstream pour point for each sub-basin: shared boundary with downstream_id (or outlet point for SINK)
    geom_by_id = dict(zip(ids, basin.geometry))
    pour_pts = {}
    for _, row in basin.iterrows():
        sid, did = row["subbasin_id"], row["downstream_id"]
        if did == "SINK":
            pour_pts[sid] = (float(outlet_lat), float(outlet_lon))
        elif did in geom_by_id:
            shared = row.geometry.boundary.intersection(geom_by_id[did].boundary)
            if not shared.is_empty:
                pt = shared.representative_point()
                pour_pts[sid] = (float(pt.y), float(pt.x))
            else:
                pour_pts[sid] = (float(row["rep_lat"]), float(row["rep_lon"]))
        else:
            pour_pts[sid] = (float(row["rep_lat"]), float(row["rep_lon"]))

    basin_eval = basin.copy()
    basin_eval["UP_AREA_U"] = [up_area_map[s] for s in ids]
    cand = basin_eval[basin_eval["UP_AREA_U"] >= 150.0].copy()
    if len(cand) < 12:
        cand = basin_eval.sort_values("UP_AREA_U", ascending=False).head(min(16, len(basin_eval))).copy()
    else:
        cand = cand.sort_values("UP_AREA_U", ascending=False).head(16).copy()
    print(f"    snapping {len(cand)} candidate reaches (UP_AREA >= {cand['UP_AREA_U'].min():.0f} km2) to GloFAS 0.05 deg grid...")

    # Step 1: 9-point 3x3 0.045 deg stencil around downstream pour point in 2022 to snap onto river channel
    stencil_offs = [(dlat, dlon) for dlat in (0.0, 0.045, -0.045) for dlon in (0.0, 0.045, -0.045)]
    probe_pts = []
    for _, row in cand.iterrows():
        sid = row["subbasin_id"]
        plat, plon = pour_pts[sid]
        for dlat, dlon in stencil_offs:
            probe_pts.append((sid, float(row["UP_AREA_U"]), plat + dlat, plon + dlon))

    snapped = {}
    batch = 15
    for i in range(0, len(probe_pts), batch):
        sub = probe_pts[i:i + batch]
        data = _http_get_json(
            "https://flood-api.open-meteo.com/v1/flood",
            params={
                "latitude": ",".join(f"{x[2]:.4f}" for x in sub),
                "longitude": ",".join(f"{x[3]:.4f}" for x in sub),
                "start_date": "2022-01-01",
                "end_date": "2022-12-31",
                "daily": "river_discharge",
                "timezone": "GMT",
            },
            timeout=60,
        )
        if isinstance(data, dict):
            data = [data]
        for (sb_id, up_a, pla, plo), item in zip(sub, data):
            q_arr = pd.to_numeric(item["daily"]["river_discharge"], errors="coerce")
            q_mean = float(np.nanmean(q_arr)) if np.isfinite(q_arr).any() else 0.0
            q_min = float(np.nanmin(q_arr)) if np.isfinite(q_arr).any() else 0.0
            q_ann_mm = q_mean * 86.4 * 365.0 / up_a
            rr = q_ann_mm / max(up_p_map.get(sb_id, 1500.0), 200.0)
            rr_floor = min_rr_map.get(sb_id, 0.04)
            in_band = (rr_floor <= rr <= 0.95) and (q_min > 0.01)
            prev = snapped.get(sb_id)
            score = (1 if in_band else 0, -abs(rr - 0.35), q_mean)
            if prev is None or score > prev[0]:
                snapped[sb_id] = (score, pla, plo, up_a, rr, q_min)
        time.sleep(3.5)

    valid_snaps = [
        (sb_id, v[1], v[2], v[3], v[4])
        for sb_id, v in snapped.items()
        if (min_rr_map.get(sb_id, 0.04) <= v[4] <= 0.95) and (v[5] > 0.01)
    ]
    print(f"    {len(valid_snaps)}/{len(cand)} perennial reaches passed Budyko runoff-ratio snapping check")
    if len(valid_snaps) < 5:
        raise RuntimeError(f"Only {len(valid_snaps)} reaches snapped cleanly to GloFAS (< 5 required)")

    # Step 2: Fetch full 2005-2023 daily discharge for snapped reaches
    gauge_rows = []
    batch = 2
    n_gbatches = (len(valid_snaps) + batch - 1) // batch
    for i in range(0, len(valid_snaps), batch):
        sub = valid_snaps[i:i + batch]
        data = _http_get_json(
            "https://flood-api.open-meteo.com/v1/flood",
            params={
                "latitude": ",".join(f"{x[1]:.4f}" for x in sub),
                "longitude": ",".join(f"{x[2]:.4f}" for x in sub),
                "start_date": f"{y0}-01-01",
                "end_date": f"{y1}-12-31",
                "daily": "river_discharge",
                "timezone": "GMT",
            },
            timeout=120,
        )
        if isinstance(data, dict):
            data = [data]
        for (sb_id, _, _, up_a, _), item in zip(sub, data):
            d = item["daily"]
            df_q = pd.DataFrame({
                "date": pd.to_datetime(d["time"]),
                "q_m3s": pd.to_numeric(d["river_discharge"], errors="coerce"),
            }).dropna()
            df_q["year"] = df_q["date"].dt.year
            df_q["month"] = df_q["date"].dt.month
            # Convert daily m3/s to daily mm depth over upstream contributing area UP_AREA (km2):
            # 1 m3/s * 86400 s/day / (UP_AREA_km2 * 1e6 m2/km2) * 1000 mm/m = 86.4 / UP_AREA_km2
            df_q["q_mm_day"] = df_q["q_m3s"] * 86.4 / up_a
            monthly = df_q.groupby(["year", "month"], as_index=False)["q_mm_day"].sum()
            for yr, grp in monthly.groupby("year"):
                if len(grp) != 12:
                    continue
                mvals = grp.sort_values("month")["q_mm_day"].to_numpy()
                roll3 = (mvals[:-2] + mvals[1:-1] + mvals[2:]) / 3.0
                q_low = float(np.min(roll3))
                q_peak = float(np.max(mvals))
                if q_low > 0 and q_peak > 0:
                    gauge_rows.append((sb_id, int(yr), q_low, q_peak))
        bnum = i // batch + 1
        print(f"    GloFAS history batch {bnum}/{n_gbatches} OK")
        if bnum < n_gbatches:
            time.sleep(5.0)

    gdf_out = pd.DataFrame(gauge_rows, columns=["subbasin_id", "year", "q_low_obs_mm", "q_peak_obs_mm"])
    info = {"n_gauged_reaches": int(gdf_out["subbasin_id"].nunique()), "n_gauge_years": int(len(gdf_out))}
    print(f"    GloFAS gauge dataset: {info['n_gauged_reaches']} reaches, {info['n_gauge_years']} gauge-years")
    return gdf_out, info


def _sample_points_inside_polygons(basin: gpd.GeoDataFrame, n_pts: int = 25, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic interior sample points per sub-basin polygon."""
    rng = np.random.default_rng(seed)
    sb_idx, lons, lats = [], [], []
    for idx, row in basin.iterrows():
        geom = row.geometry
        minx, miny, maxx, maxy = geom.bounds
        pts_x, pts_y = [], []
        tries = 0
        while len(pts_x) < n_pts and tries < n_pts * 20:
            tries += 1
            x = rng.uniform(minx, maxx)
            y = rng.uniform(miny, maxy)
            if geom.contains(Point(x, y)):
                pts_x.append(x)
                pts_y.append(y)
        while len(pts_x) < n_pts:
            pts_x.append(float(row["rep_lon"]))
            pts_y.append(float(row["rep_lat"]))
        sb_idx.extend([idx] * n_pts)
        lons.extend(pts_x)
        lats.extend(pts_y)
    return np.array(sb_idx), np.array(lons), np.array(lats)


def _sign_pc_href(href: str) -> str:
    return _http_get_json("https://planetarycomputer.microsoft.com/api/sas/v1/sign", params={"href": href})["href"]


def _select_dry_season_months(basin: gpd.GeoDataFrame, clim: pd.DataFrame | None) -> tuple[int, int]:
    """Select the optimal 2-month MODIS dry-season compositing window using ERA5-Land climatology."""
    if clim is None or clim.empty:
        return (1, 2)
    mean_lat = float(basin["rep_lat"].mean())
    mc = clim.groupby("month", as_index=False).agg(p=("precip_mm", "mean"), pet=("pet_mm", "mean"))
    # Avoid freezing winter months at high northern latitudes (snow/dormancy bias in NDVI)
    if mean_lat > 35.0:
        mc = mc[mc["month"].between(4, 10)].copy()
    mc = mc.sort_values("month").reset_index(drop=True)
    # Score 2-consecutive-month pairs by lowest net water balance (P - PET) or precipitation
    best_pair, best_score = (1, 2), float("inf")
    months = list(mc["month"])
    pvals = dict(zip(mc["month"], mc["p"] - 0.35 * mc["pet"]))
    for m1 in months:
        m2 = 1 if m1 == 12 else m1 + 1
        if m2 in pvals:
            sc = pvals[m1] + pvals[m2]
            if sc < best_score:
                best_score = sc
                best_pair = (int(m1), int(m2))
    return best_pair


def fetch_landcover_pc(basin: gpd.GeoDataFrame, y0: int, y1: int, clim: pd.DataFrame | None = None,
                       cache_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    dry_m1, dry_m2 = _select_dry_season_months(basin, clim)
    print(f"  fetching Sentinel-2 10m LULC (2017-{y1}) + MODIS NDVI (months {dry_m1}-{dry_m2}, {y0}-{y1}) from Planetary Computer...")
    minx, miny, maxx, maxy = basin.total_bounds
    bbox_str = f"{minx:.4f},{miny:.4f},{maxx:.4f},{maxy:.4f}"

    sb_idx, lons, lats = _sample_points_inside_polygons(basin, n_pts=25, seed=2026)
    n_sb = len(basin)

    # 1. Sentinel-2 Annual LULC (io-lulc-annual-v02, 2017..2023)
    s2_cache = cache_dir / "s2_lulc.json" if cache_dir else None
    if s2_cache and s2_cache.exists():
        raw_s2 = json.loads(s2_cache.read_text(encoding="utf-8"))
        s2_tree = {int(k): np.array(v, float) for k, v in raw_s2["tree"].items()}
        s2_crop = {int(k): np.array(v, float) for k, v in raw_s2["crop"].items()}
        print(f"    [cache hit] s2_lulc.json ({len(s2_tree)} years)")
    else:
        stac_lulc = _http_get_json(
            "https://planetarycomputer.microsoft.com/api/stac/v1/collections/io-lulc-annual-v02/items",
            params={"bbox": bbox_str, "limit": 100},
        )
        items_by_yr = defaultdict(list)
        for feat in stac_lulc.get("features", []):
            dt = feat["properties"].get("datetime") or feat["properties"].get("start_datetime", "")
            yr = int(dt[:4])
            if 2017 <= yr <= y1:
                items_by_yr[yr].append(feat)

        s2_tree = {}
        s2_crop = {}
        with rasterio.Env(GDAL_HTTP_TIMEOUT="45", GDAL_HTTP_MAX_RETRY="3", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            for yr in sorted(items_by_yr):
                cls_vals = np.zeros(len(lons), dtype=int)
                for feat in items_by_yr[yr]:
                    signed = _sign_pc_href(feat["assets"]["data"]["href"])
                    with rasterio.open(signed) as src:
                        tr = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                        xs, ys = tr.transform(lons, lats)
                        b = src.bounds
                        in_tile = (xs >= b.left) & (xs <= b.right) & (ys >= b.bottom) & (ys <= b.top) & (cls_vals == 0)
                        if np.any(in_tile):
                            sampled = np.array([v[0] for v in src.sample(zip(xs[in_tile], ys[in_tile]))], dtype=int)
                            cls_vals[in_tile] = sampled
                t_arr = np.zeros(n_sb)
                c_arr = np.zeros(n_sb)
                for k in range(n_sb):
                    sub_c = cls_vals[sb_idx == k]
                    valid = sub_c[sub_c > 0]
                    if len(valid) > 0:
                        t_arr[k] = np.mean(valid == 2)
                        c_arr[k] = np.mean(valid == 5)
                s2_tree[yr] = t_arr
                s2_crop[yr] = c_arr
                print(f"    Sentinel-2 LULC {yr}: mean tree share = {t_arr.mean():.3f}, crop share = {c_arr.mean():.3f}")
        if s2_cache:
            s2_cache.write_text(json.dumps({
                "tree": {str(k): v.tolist() for k, v in s2_tree.items()},
                "crop": {str(k): v.tolist() for k, v in s2_crop.items()},
            }), encoding="utf-8")

    # 2. MODIS 250m NDVI (modis-13Q1-061, dry season months chosen by ERA5 climatology)
    sb_idx_m, lons_m, lats_m = _sample_points_inside_polygons(basin, n_pts=5, seed=2027)

    ndvi_by_yr = {}
    with rasterio.Env(GDAL_HTTP_TIMEOUT="45", GDAL_HTTP_MAX_RETRY="3", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for yr in range(y0, y1 + 1):
            y_end = yr + 1 if dry_m2 < dry_m1 else yr
            end_day = calendar.monthrange(y_end, dry_m2)[1]
            dt_win = f"{yr}-{dry_m1:02d}-01T00:00:00Z/{y_end}-{dry_m2:02d}-{end_day:02d}T23:59:59Z"
            stac_m = _http_get_json(
                "https://planetarycomputer.microsoft.com/api/stac/v1/collections/modis-13Q1-061/items",
                params={"bbox": bbox_str, "datetime": dt_win, "limit": 20},
            )
            feats = stac_m.get("features", [])
            if not feats:
                continue
            def _fdate(f):
                p = f["properties"]
                return (p.get("datetime") or p.get("start_datetime") or "")[:10]
            first_date = _fdate(feats[0])
            date_feats = [f for f in feats if _fdate(f) == first_date]
            nd_vals = np.full(len(lons_m), np.nan, dtype=float)
            for feat in date_feats:
                asset_key = "250m_16_days_NDVI"
                if asset_key not in feat["assets"]:
                    continue
                signed = _sign_pc_href(feat["assets"][asset_key]["href"])
                with rasterio.open(signed) as src:
                    tr = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                    xs, ys = tr.transform(lons_m, lats_m)
                    b = src.bounds
                    in_tile = (xs >= b.left) & (xs <= b.right) & (ys >= b.bottom) & (ys <= b.top) & np.isnan(nd_vals)
                    if np.any(in_tile):
                        raw = np.array([v[0] for v in src.sample(zip(xs[in_tile], ys[in_tile]))], dtype=float)
                        raw = np.where((raw < -2000) | (raw > 10000), np.nan, raw * 0.0001)
                        nd_vals[in_tile] = raw
            sb_nd = np.array([np.nanmean(nd_vals[sb_idx_m == k]) for k in range(n_sb)])
            sb_nd = np.where(np.isnan(sb_nd), np.nanmedian(sb_nd), sb_nd)
            ndvi_by_yr[yr] = sb_nd
        print(f"    MODIS 250m dry-season NDVI retrieved for {len(ndvi_by_yr)}/{y1 - y0 + 1} years")

    # 3. Harmonize 2005-2023 continuous tree cover share
    # Fit basin-wide pooled sensitivity d(tree_share)/d(ndvi) over overlap years (2017-2023)
    overlap_yrs = sorted(set(s2_tree.keys()) & set(ndvi_by_yr.keys()))
    if len(overlap_yrs) >= 2:
        t_mat = np.column_stack([s2_tree[y] for y in overlap_yrs])
        n_mat = np.column_stack([ndvi_by_yr[y] for y in overlap_yrs])
        # Demean by subbasin to estimate temporal NDVI -> tree cover slope
        dt = (t_mat - t_mat.mean(axis=1, keepdims=True)).ravel()
        dn = (n_mat - n_mat.mean(axis=1, keepdims=True)).ravel()
        slope_global = float(np.clip(np.dot(dn, dt) / max(np.dot(dn, dn), 1e-6), 0.1, 1.5))
        t_base = t_mat.mean(axis=1)
        n_base = n_mat.mean(axis=1)
    else:
        raise RuntimeError("Insufficient overlap years between Sentinel-2 LULC and MODIS NDVI")

    lc_rows = []
    for yr in range(y0, y1 + 1):
        if yr in s2_tree:
            cov = s2_tree[yr]
        elif yr in ndvi_by_yr:
            cov = t_base + slope_global * (ndvi_by_yr[yr] - n_base)
        else:
            cov = t_base
        cov = np.clip(cov, 0.01, 0.95)
        for k, sb_id in enumerate(basin["subbasin_id"]):
            lc_rows.append((sb_id, yr, float(cov[k])))

    lc_df = pd.DataFrame(lc_rows, columns=["subbasin_id", "year", "agro_cover_share"])
    crop_vals = [v for v in s2_crop.values()]
    mean_crop = float(np.mean(np.column_stack(crop_vals))) if crop_vals else 0.0
    info = {
        "sentinel2_years": sorted(s2_tree.keys()),
        "modis_years": sorted(ndvi_by_yr.keys()),
        "modis_dry_months": [int(dry_m1), int(dry_m2)],
        "ndvi_to_tree_temporal_slope": round(slope_global, 4),
        "mean_tree_share": round(float(lc_df["agro_cover_share"].mean()), 4),
        "min_tree_share": round(float(lc_df["agro_cover_share"].min()), 4),
        "max_tree_share": round(float(lc_df["agro_cover_share"].max()), 4),
        "mean_crop_share": round(mean_crop, 4),
    }
    return lc_df, info


def ingest_basin(basin_id: str, region: str | None = None, outlet_lat: float | None = None,
                 outlet_lon: float | None = None, crs_projected: str | None = None,
                 continent: str | None = None) -> Path:
    if basin_id in PRESETS:
        p = PRESETS[basin_id]
        outlet_lat = p["outlet_lat"] if outlet_lat is None else outlet_lat
        outlet_lon = p["outlet_lon"] if outlet_lon is None else outlet_lon
        crs_projected = p["crs_projected"] if crs_projected is None else crs_projected
        cont = continent or p["continent"]
        hybas_zip, hybas_url = CONTINENT_HYBAS[cont]
        y0, y1 = p["first_year"], p["last_year"]
        basin_name = p["basin_name"]
    else:
        if outlet_lat is None or outlet_lon is None:
            raise ValueError(f"Unknown preset '{basin_id}'. Provide --outlet-lat and --outlet-lon.")
        cont = continent or _infer_continent(outlet_lat, outlet_lon)
        crs_projected = crs_projected or _infer_utm_epsg(outlet_lat, outlet_lon)
        hybas_zip, hybas_url = CONTINENT_HYBAS[cont]
        y0, y1 = 2005, 2023
        basin_name = basin_id

    print(f"\n=======================================================")
    print(f" [REAL DATA INGESTION] {basin_name}")
    print(f"=======================================================")

    # Backup existing synthetic data/raw if present so it is never lost
    synth_backup = C.ROOT / "data" / "raw_synthetic"
    if (C.RAW / "ground_truth.csv").exists() and not synth_backup.exists():
        shutil.copytree(C.RAW, synth_backup)
        print("  backed up synthetic raw files -> data/raw_synthetic/")

    # Remove stale synthetic-only files from data/raw/
    for stale in ["household_panel.csv", "clusters.csv", "cluster_cover_annual.csv", "ground_truth.csv"]:
        sp = C.RAW / stale
        if sp.exists():
            sp.unlink()

    zip_path = ensure_hydrobasins(hybas_url, C.ROOT / "data" / "cache" / hybas_zip)
    slug = basin_id.lower()
    cache_dir = C.ROOT / "data" / "cache" / slug
    cache_dir.mkdir(parents=True, exist_ok=True)

    basin = extract_basin_polygons(zip_path, outlet_lat, outlet_lon, crs_projected)
    if (cache_dir / "terrain.csv").exists():
        terrain = pd.read_csv(cache_dir / "terrain.csv", dtype={"subbasin_id": str})
        print("  [cache hit] terrain.csv")
    else:
        terrain = fetch_terrain(basin)
        terrain.to_csv(cache_dir / "terrain.csv", index=False)

    if (cache_dir / "soil.csv").exists():
        soil = pd.read_csv(cache_dir / "soil.csv", dtype={"subbasin_id": str})
        soil_src = "ISRIC SoilGrids 2.0 250m VRT (cached)"
        print("  [cache hit] soil.csv")
    else:
        soil, soil_src = fetch_soilgrids(basin)
        soil.to_csv(cache_dir / "soil.csv", index=False)

    sub = basin[["subbasin_id", "downstream_id", "area_km2"]].merge(terrain, on="subbasin_id").merge(soil, on="subbasin_id")
    sub = sub[["subbasin_id", "downstream_id", "region_id", "area_km2", "mean_slope_deg",
               "mean_twi", "soil_smax_mm", "soc_gkg", "clay_pct"]]
    errs = C.validate_frame(sub, "raw_subbasins")
    if errs:
        raise ValueError("raw_subbasins validation failed:\n" + "\n".join(errs))

    if (cache_dir / "climate_monthly.csv").exists():
        clim = pd.read_csv(cache_dir / "climate_monthly.csv", dtype={"subbasin_id": str})
        print("  [cache hit] climate_monthly.csv")
    else:
        clim = fetch_climate_era5(basin, y0, y1, cache_dir=cache_dir)
        clim.to_csv(cache_dir / "climate_monthly.csv", index=False, float_format="%.6g")

    if (cache_dir / "gauge_obs.csv").exists():
        gauge = pd.read_csv(cache_dir / "gauge_obs.csv", dtype={"subbasin_id": str})
        gauge_info = {"n_gauged_reaches": int(gauge["subbasin_id"].nunique()), "n_gauge_years": int(len(gauge))}
        print("  [cache hit] gauge_obs.csv")
    else:
        gauge, gauge_info = fetch_glofas_discharge(basin, clim, y0, y1, outlet_lat, outlet_lon)
        gauge.to_csv(cache_dir / "gauge_obs.csv", index=False, float_format="%.6g")

    if (cache_dir / "landcover_annual.csv").exists() and (cache_dir / "lc_info.json").exists():
        landcover = pd.read_csv(cache_dir / "landcover_annual.csv", dtype={"subbasin_id": str})
        lc_info = json.loads((cache_dir / "lc_info.json").read_text(encoding="utf-8"))
        print("  [cache hit] landcover_annual.csv")
    else:
        landcover, lc_info = fetch_landcover_pc(basin, y0, y1, clim=clim, cache_dir=cache_dir)
        landcover.to_csv(cache_dir / "landcover_annual.csv", index=False, float_format="%.6g")
        (cache_dir / "lc_info.json").write_text(json.dumps(lc_info), encoding="utf-8")

    adopt = pd.DataFrame({"subbasin_id": sub["subbasin_id"], "adopt_year": np.nan})

    # Save to data/raw/ AND archive copy in data/raw_<slug>/
    raw_archive = C.ROOT / "data" / f"raw_{slug}"
    for target in [C.RAW, raw_archive]:
        target.mkdir(parents=True, exist_ok=True)
        sub.to_csv(target / "subbasins.csv", index=False, float_format="%.6g")
        clim.to_csv(target / "climate_monthly.csv", index=False, float_format="%.6g")
        gauge.to_csv(target / "gauge_obs.csv", index=False, float_format="%.6g")
        landcover.to_csv(target / "landcover_annual.csv", index=False, float_format="%.6g")
        adopt.to_csv(target / "program_adoption.csv", index=False)
        basin[["subbasin_id", "downstream_id", "HYBAS_ID", "NEXT_DOWN", "UP_AREA", "SUB_AREA", "area_km2", "geometry"]].to_file(
            target / "basin_subbasins.gpkg", driver="GPKG"
        )

    manifest = {
        "basin_id": basin_id,
        "basin_name": basin_name,
        "region": region,
        "ingested_utc": datetime.now(timezone.utc).isoformat(),
        "crs_projected": crs_projected,
        "outlet": {"lat": outlet_lat, "lon": outlet_lon},
        "n_subbasins": int(len(sub)),
        "total_area_km2": round(float(sub["area_km2"].sum()), 2),
        "years": [y0, y1],
        "sources": {
            "hydrography": f"HydroSHEDS HydroBASINS Level 8 ({hybas_zip})",
            "elevation_terrain": "Copernicus GLO-30 DEM via Open-Meteo Elevation API",
            "soil": soil_src,
            "climate": "ERA5-Land daily precipitation & FAO-ET0 via Open-Meteo Archive API",
            "discharge": f"Copernicus GloFAS v4 daily river discharge ({gauge_info['n_gauged_reaches']} snapped reaches, {gauge_info['n_gauge_years']} gauge-years)",
            "landcover": f"Microsoft Planetary Computer Sentinel-2 10m LULC (2017-{y1}) + MODIS 250m NDVI ({y0}-{y1})",
        },
        "landcover_stats": lc_info,
        "gauge_stats": gauge_info,
    }
    for target in [C.RAW, raw_archive]:
        (target / "ingestion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n[SUCCESS] Ingested {len(sub)} real sub-basins ({sub['area_km2'].sum():,.1f} km2) into data/raw/ and data/raw_{slug}/")
    return C.RAW / "ingestion_manifest.json"
