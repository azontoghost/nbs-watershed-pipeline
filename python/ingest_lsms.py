"""Track A Empirical Adapter: World Bank LSMS-ISA Microdata Ingestion.

Harmonizes geo-referenced LSMS-ISA household/plot panels (Malawi IHPS, Uganda UNPS,
Tanzania NPS, Kenya KIHBS/MLS) with a HydroBASINS watershed GeoPackage and annual
tree-cover/soil/terrain layers:

  1. Reads household/plot yield & input files (.dta or .csv) and cluster GPS coords
  2. Spatially assigns displaced cluster coordinates (2-5 km) to subbasins
  3. Extracts 5 km cluster-buffer tree cover, slope, TWI, SOC, clay covariates
  4. Validates and writes data/raw/household_panel.csv, clusters.csv,
     cluster_cover_annual.csv matching config/contracts.json

Usage:
    python cli.py ingest-lsms --country tanzania --lsms-dir path/to/lsms_files
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

import common as C

# Standardized LSMS-ISA column alias mappings across Eastern/Southern Africa waves
COUNTRY_SCHEMAS = {
    "tanzania": {
        "hh_id": ["y4_hhid", "y3_hhid", "y2_hhid", "hhid", "hh_id"],
        "cluster_id": ["clusterid", "cluster_id", "ea_id", "psu"],
        "year": ["year", "survey_year", "wave_year"],
        "lat": ["lat_dd_mod", "lat_modified", "latitude", "lat"],
        "lon": ["lon_dd_mod", "lon_modified", "longitude", "lon"],
        "log_yield_ha": ["log_yield_ha", "ln_yield_ha"],
        "yield_kg_ha": ["yield_kg_ha", "maize_yield_kgha"],
        "harvest_kg": ["harv_qty_kg", "harvest_kg", "ag4a_28", "ag4a_15"],
        "farm_size_ha": ["farm_size_ha", "plot_area_ha", "area_ha", "gps_area_ha", "ag2a_09"],
        "fert_kg_ha": ["fert_kg_ha", "inorg_fert_kgha"],
        "fert_kg": ["fert_kg", "ag3a_47"],
        "plot_slope_deg": ["plot_slope_deg", "slope_deg", "srtm_slope", "dist_slope"],
    },
    "malawi": {
        "hh_id": ["case_id", "hhid", "y4_hhid", "hh_id"],
        "cluster_id": ["ea_id", "cluster_id", "clusterid", "psu"],
        "year": ["year", "survey_year", "res_year"],
        "lat": ["lat_modified", "lat_dd_mod", "latitude", "lat"],
        "lon": ["lon_modified", "lon_dd_mod", "longitude", "lon"],
        "log_yield_ha": ["log_yield_ha", "ln_yield_ha"],
        "yield_kg_ha": ["yield_kg_ha", "maize_yield_kgha"],
        "harvest_kg": ["harvest_kg", "ag_g13a"],
        "farm_size_ha": ["farm_size_ha", "plot_area_ha", "area_ha", "ag_c04c"],
        "fert_kg_ha": ["fert_kg_ha"],
        "fert_kg": ["fert_kg", "ag_f16"],
        "plot_slope_deg": ["plot_slope_deg", "slope_deg", "ssa_aez_slope"],
    },
    "uganda": {
        "hh_id": ["HHID", "hhid", "hh_id"],
        "cluster_id": ["ea_id", "cluster_id", "comm", "ea"],
        "year": ["year", "survey_year", "wave"],
        "lat": ["lat_mod", "lat_dd_mod", "latitude", "lat"],
        "lon": ["lon_mod", "lon_dd_mod", "longitude", "lon"],
        "log_yield_ha": ["log_yield_ha"],
        "yield_kg_ha": ["yield_kg_ha"],
        "harvest_kg": ["harvest_kg", "a5aq6a"],
        "farm_size_ha": ["farm_size_ha", "plot_area_ha", "area_ha", "a2aq5"],
        "fert_kg_ha": ["fert_kg_ha"],
        "fert_kg": ["fert_kg"],
        "plot_slope_deg": ["plot_slope_deg", "slope_deg"],
    },
    "kenya": {
        "hh_id": ["hhid", "hh_id", "household_id"],
        "cluster_id": ["cluster_id", "cluster", "ea_id", "psu"],
        "year": ["year", "survey_year"],
        "lat": ["lat_dd_mod", "lat_mod", "latitude", "lat"],
        "lon": ["lon_dd_mod", "lon_mod", "longitude", "lon"],
        "log_yield_ha": ["log_yield_ha"],
        "yield_kg_ha": ["yield_kg_ha"],
        "harvest_kg": ["harvest_kg"],
        "farm_size_ha": ["farm_size_ha", "area_ha"],
        "fert_kg_ha": ["fert_kg_ha"],
        "fert_kg": ["fert_kg"],
        "plot_slope_deg": ["plot_slope_deg", "slope_deg"],
    },
}


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".dta":
        return pd.read_stata(path, convert_categoricals=False)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _pick_col(df: pd.DataFrame, candidates: list[str], required: bool = False, label: str = "") -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    if required:
        raise KeyError(f"Could not find required LSMS column for '{label}'. Tried {candidates}; found {list(df.columns)[:20]}")
    return None


def _load_lsms_tables(lsms_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load agricultural plot/household table and geovariables table from lsms_dir."""
    files = sorted(list(lsms_dir.glob("*.csv")) + list(lsms_dir.glob("*.dta")) + list(lsms_dir.glob("*.parquet")))
    if not files:
        raise FileNotFoundError(f"No .csv, .dta, or .parquet files found in {lsms_dir}")

    ag_df, geo_df = None, None
    for f in files:
        nm = f.stem.lower()
        if any(k in nm for k in ("geo", "gps", "coord", "cluster")):
            geo_df = _read_table(f)
        elif any(k in nm for k in ("hh", "household", "ag", "plot", "panel", "yield")):
            ag_df = _read_table(f)
    if ag_df is None:
        ag_df = _read_table(files[0])
    if geo_df is None:
        geo_df = ag_df
    return ag_df, geo_df


def ingest_lsms_panel(
    country: str,
    lsms_dir: Path,
    raw_dir: Path | None = None,
    buffer_km: float = 5.0,
    write_to_raw: bool = True,
) -> dict:
    """Harmonize LSMS-ISA microdata to basin sub-basins and validate data contracts."""
    c_key = country.lower()
    if c_key not in COUNTRY_SCHEMAS:
        raise ValueError(f"Unsupported LSMS country '{country}'. Choose from {sorted(COUNTRY_SCHEMAS)}")
    sch = COUNTRY_SCHEMAS[c_key]
    raw_dir = raw_dir or C.RAW

    gpkg_path = raw_dir / "basin_subbasins.gpkg"
    sub_path = raw_dir / "subbasins.csv"
    lc_path = raw_dir / "landcover_annual.csv"
    for req in (gpkg_path, sub_path, lc_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing basin file {req}; ingest basin first.")

    basin = gpd.read_file(gpkg_path)
    basin["subbasin_id"] = basin["subbasin_id"].astype(str)
    sub_df = pd.read_csv(sub_path, dtype={"subbasin_id": str})
    lc_df = pd.read_csv(lc_path, dtype={"subbasin_id": str})

    ag_df, geo_df = _load_lsms_tables(Path(lsms_dir))
    c_hh = _pick_col(ag_df, sch["hh_id"], required=True, label="hh_id")
    c_cl_ag = _pick_col(ag_df, sch["cluster_id"], required=True, label="cluster_id")
    c_yr = _pick_col(ag_df, sch["year"], required=True, label="year")
    c_area = _pick_col(ag_df, sch["farm_size_ha"], required=True, label="farm_size_ha")

    c_ly = _pick_col(ag_df, sch["log_yield_ha"])
    c_yk = _pick_col(ag_df, sch["yield_kg_ha"])
    c_hv = _pick_col(ag_df, sch["harvest_kg"])
    if c_ly is None and c_yk is None and c_hv is None:
        raise KeyError("Need one of log_yield_ha, yield_kg_ha, or harvest_kg in LSMS table.")

    c_fkha = _pick_col(ag_df, sch["fert_kg_ha"])
    c_fkg = _pick_col(ag_df, sch["fert_kg"])
    c_slp = _pick_col(ag_df, sch["plot_slope_deg"])

    # Prepare cluster coordinates
    c_cl_geo = _pick_col(geo_df, sch["cluster_id"], required=True, label="geo cluster_id")
    c_lat = _pick_col(geo_df, sch["lat"], required=True, label="latitude")
    c_lon = _pick_col(geo_df, sch["lon"], required=True, label="longitude")
    clusters_raw = geo_df[[c_cl_geo, c_lat, c_lon]].copy()
    clusters_raw.columns = ["cluster_id", "lat", "lon"]
    clusters_raw["cluster_id"] = clusters_raw["cluster_id"].astype(str)
    clusters_raw["lat"] = pd.to_numeric(clusters_raw["lat"], errors="coerce")
    clusters_raw["lon"] = pd.to_numeric(clusters_raw["lon"], errors="coerce")
    clusters_raw = clusters_raw.dropna(subset=["lat", "lon"]).groupby("cluster_id", as_index=False).mean()

    # Spatial join (with CRS reprojection and 5 km buffer extraction respecting GPS offset)
    proj_crs = basin.estimate_utm_crs() or "EPSG:32636"
    basin_p = basin.to_crs(proj_crs)
    pts_gdf = gpd.GeoDataFrame(
        clusters_raw,
        geometry=[Point(xy) for xy in zip(clusters_raw["lon"], clusters_raw["lat"])],
        crs="EPSG:4326",
    ).to_crs(proj_crs)

    # First exact within-polygon join, then buffer-overlap join within buffer_km
    joined = gpd.sjoin(pts_gdf, basin_p[["subbasin_id", "geometry"]], how="inner", predicate="within")
    joined = joined.drop(columns=[c for c in joined.columns if c.startswith("index_")]).drop_duplicates("cluster_id")
    if joined.empty:
        raise ValueError(f"Zero LSMS clusters from {lsms_dir} fall inside basin polygons ({gpkg_path}).")

    # Compute 5 km cluster-buffer covariates via area-weighted intersection over sub-basins
    buf_m = float(buffer_km) * 1000.0
    sb_meta = sub_df.set_index("subbasin_id")[["mean_slope_deg", "mean_twi", "soc_gkg", "clay_pct"]]
    lc_piv = lc_df.pivot(index="year", columns="subbasin_id", values="agro_cover_share")
    years_lc = sorted(int(y) for y in lc_piv.index)

    cl_rows = []
    cl_cov_rows = []
    for _, crow in joined.iterrows():
        cid = str(crow["cluster_id"])
        prim_sb = str(crow["subbasin_id"])
        buf_geom = crow.geometry.buffer(buf_m)
        hits = basin_p[basin_p.intersects(buf_geom)].copy()
        if hits.empty:
            weights = pd.Series([1.0], index=[prim_sb])
        else:
            inter_a = hits.geometry.intersection(buf_geom).area.to_numpy()
            if inter_a.sum() <= 0:
                weights = pd.Series([1.0], index=[prim_sb])
            else:
                weights = pd.Series(inter_a / inter_a.sum(), index=hits["subbasin_id"].astype(str))
        valid_ids = [s for s in weights.index if s in sb_meta.index]
        w = weights.loc[valid_ids]
        w = w / w.sum()
        b_slope = float((sb_meta.loc[valid_ids, "mean_slope_deg"] * w).sum())
        b_twi = float((sb_meta.loc[valid_ids, "mean_twi"] * w).sum())
        b_soc = float((sb_meta.loc[valid_ids, "soc_gkg"] * w).sum())
        b_clay = float((sb_meta.loc[valid_ids, "clay_pct"] * w).sum())
        cl_rows.append({
            "cluster_id": cid,
            "subbasin_id": prim_sb,
            "buffer_slope_deg": b_slope,
            "buffer_twi": b_twi,
            "buffer_soc_gkg": b_soc,
            "buffer_clay_pct": b_clay,
        })
        for yr in years_lc:
            vals = lc_piv.loc[yr, valid_ids].astype(float)
            cl_cov_rows.append({
                "cluster_id": cid,
                "year": int(yr),
                "buffer_agro_share": float((vals * w).sum()),
            })

    clusters_df = pd.DataFrame(cl_rows)
    cl_cov_df = pd.DataFrame(cl_cov_rows)

    # Standardize household panel and aggregate to (hh_id, year)
    hh = pd.DataFrame({
        "hh_id": ag_df[c_hh].astype(str).str.strip(),
        "cluster_id": ag_df[c_cl_ag].astype(str).str.strip(),
        "year": pd.to_numeric(ag_df[c_yr], errors="coerce"),
        "farm_size_ha": pd.to_numeric(ag_df[c_area], errors="coerce").clip(lower=0.01),
    })
    if c_ly is not None:
        hh["log_yield_ha"] = pd.to_numeric(ag_df[c_ly], errors="coerce")
    elif c_yk is not None:
        yk = pd.to_numeric(ag_df[c_yk], errors="coerce").clip(lower=1.0)
        hh["log_yield_ha"] = np.log(yk)
    else:
        hv = pd.to_numeric(ag_df[c_hv], errors="coerce").clip(lower=1.0)
        hh["log_yield_ha"] = np.log(hv / hh["farm_size_ha"])

    if c_fkha is not None:
        hh["fert_kg_ha"] = pd.to_numeric(ag_df[c_fkha], errors="coerce").fillna(0.0).clip(lower=0.0)
    elif c_fkg is not None:
        fkg = pd.to_numeric(ag_df[c_fkg], errors="coerce").fillna(0.0).clip(lower=0.0)
        hh["fert_kg_ha"] = fkg / hh["farm_size_ha"]
    else:
        hh["fert_kg_ha"] = 0.0

    hh = hh.merge(clusters_df[["cluster_id", "buffer_slope_deg"]], on="cluster_id", how="inner")
    if c_slp is not None:
        hh["plot_slope_deg"] = pd.to_numeric(ag_df.loc[hh.index, c_slp], errors="coerce").fillna(hh["buffer_slope_deg"])
    else:
        hh["plot_slope_deg"] = hh["buffer_slope_deg"]

    hh = hh.dropna(subset=["hh_id", "cluster_id", "year", "log_yield_ha", "farm_size_ha"]).copy()
    hh["year"] = hh["year"].astype(int)
    hh = hh[hh["year"].isin(years_lc)].copy()

    # Collapse plot rows to unique (hh_id, year) keys expected by contracts.json
    hh_panel = hh.groupby(["hh_id", "year"], as_index=False).agg(
        cluster_id=("cluster_id", "first"),
        log_yield_ha=("log_yield_ha", "mean"),
        farm_size_ha=("farm_size_ha", "sum"),
        fert_kg_ha=("fert_kg_ha", "mean"),
        plot_slope_deg=("plot_slope_deg", "mean"),
    )[["hh_id", "cluster_id", "year", "log_yield_ha", "farm_size_ha", "fert_kg_ha", "plot_slope_deg"]]

    errs = C.validate_frame(hh_panel, "raw_household_panel")
    if errs:
        raise ValueError("LSMS household_panel failed contract validation:\n" + "\n".join(errs))

    if write_to_raw:
        hh_panel.to_csv(raw_dir / "household_panel.csv", index=False, float_format="%.6g")
        clusters_df.to_csv(raw_dir / "clusters.csv", index=False, float_format="%.6g")
        cl_cov_df.to_csv(raw_dir / "cluster_cover_annual.csv", index=False, float_format="%.6g")

    summary = {
        "country": c_key,
        "n_clusters": int(clusters_df["cluster_id"].nunique()),
        "n_subbasins_covered": int(clusters_df["subbasin_id"].nunique()),
        "n_households": int(hh_panel["hh_id"].nunique()),
        "n_hh_years": int(len(hh_panel)),
        "years": sorted(int(y) for y in hh_panel["year"].unique()),
    }
    print(f"  [LSMS-ISA] {c_key}: {summary['n_hh_years']} hh-years across {summary['n_clusters']} clusters "
          f"and {summary['n_subbasins_covered']} sub-basins (waves={summary['years']})")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ingest World Bank LSMS-ISA household panel")
    ap.add_argument("--country", required=True, choices=sorted(COUNTRY_SCHEMAS))
    ap.add_argument("--lsms-dir", required=True)
    ap.add_argument("--buffer-km", type=float, default=5.0)
    args = ap.parse_args()
    ingest_lsms_panel(args.country, Path(args.lsms_dir), buffer_km=args.buffer_km)
