"""Phase 1B - Andean Municipal Crop Yield Corroboration (Colombia EVA) & Microdata Governance Audit.

Queries Colombia's open Evaluaciones Agropecuarias Municipales (EVA) Socrata
datasets (2pnw-mmge for 2006-2018; uejq-wxrr for 2019-2023) for Huila and Tolima
municipalities intersecting the calibrated Upper Magdalena catchment, links annual
area-weighted satellite tree cover lags and SPEI-12 anomalies, and runs the exact
fixed-effects distributed-lag & drought-interaction econometric suite.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import common as C
import ingest_open_yields as IOY


COL_ADM2_URL = (
    "https://www.geoboundaries.org/data/snapshots/"
    "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/"
    "gbOpen/COL/ADM2/geoBoundaries-COL-ADM2_simplified.geojson"
)


def _norm_txt(s: object) -> str:
    txt = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return " ".join(txt.upper().strip().split())


def _http_session() -> requests.Session:
    sess = requests.Session()
    sess.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])))
    return sess


def fetch_colombia_eva_cache(force: bool = False) -> tuple[Path, Path]:
    cache_dir = C.ROOT / "data" / "cache" / "colombia_eva"
    cache_dir.mkdir(parents=True, exist_ok=True)
    adm2_path = cache_dir / "col_adm2.geojson"
    eva_path = cache_dir / "eva_huila_tolima.csv"

    sess = _http_session()
    if force or not adm2_path.exists():
        r = sess.get(COL_ADM2_URL, timeout=60)
        r.raise_for_status()
        adm2_path.write_bytes(r.content)
        print(f"  [COL EVA] Cached ADM2 boundaries -> {adm2_path}")

    if force or not eva_path.exists():
        frames = []
        # 2006-2018 historical EVA
        r1 = sess.get(
            "https://www.datos.gov.co/resource/2pnw-mmge.json",
            params={"$where": "departamento in ('HUILA','TOLIMA')", "$limit": 50000},
            timeout=60,
        )
        r1.raise_for_status()
        d1 = pd.DataFrame(r1.json())
        if not d1.empty:
            frames.append(pd.DataFrame({
                "departamento": d1["departamento"].map(_norm_txt),
                "municipio": d1["municipio"].map(_norm_txt),
                "muni_code": d1.get("c_d_mun", ""),
                "cultivo": d1["cultivo"].map(_norm_txt),
                "year": pd.to_numeric(d1["a_o"], errors="coerce"),
                "area_ha": pd.to_numeric(d1.get("rea_cosechada_ha", 0), errors="coerce"),
                "yield_t_ha": pd.to_numeric(d1["rendimiento_t_ha"], errors="coerce"),
                "source": "2pnw-mmge",
            }))

        # 2019-2023 EVA Base Agricola
        r2 = sess.get(
            "https://www.datos.gov.co/resource/uejq-wxrr.json",
            params={"$where": "upper(departamento) in ('HUILA','TOLIMA') AND a_o <= 2023", "$limit": 50000},
            timeout=60,
        )
        r2.raise_for_status()
        d2 = pd.DataFrame(r2.json())
        if not d2.empty:
            frames.append(pd.DataFrame({
                "departamento": d2["departamento"].map(_norm_txt),
                "municipio": d2["municipio"].map(_norm_txt),
                "muni_code": d2.get("c_digo_dane_municipio", ""),
                "cultivo": d2["cultivo"].map(_norm_txt),
                "year": pd.to_numeric(d2["a_o"], errors="coerce"),
                "area_ha": pd.to_numeric(d2.get("rea_cosechada", 0), errors="coerce"),
                "yield_t_ha": pd.to_numeric(d2["rendimiento"], errors="coerce"),
                "source": "uejq-wxrr",
            }))

        eva = pd.concat(frames, ignore_index=True)
        eva = eva[(eva["yield_t_ha"] > 0) & eva["year"].between(2006, 2023)].copy()
        eva.to_csv(eva_path, index=False)
        print(f"  [COL EVA] Cached {len(eva)} raw Huila/Tolima crop rows -> {eva_path}")
    return adm2_path, eva_path


def run_colombia_eva_benchmark(max_lag: int = 5) -> dict:
    cache_dir = C.ROOT / "data" / "cache" / "colombia_eva"
    adm2_path = cache_dir / "col_adm2.geojson"
    eva_path = cache_dir / "eva_huila_tolima.csv"
    if not (adm2_path.exists() and eva_path.exists()):
        raise FileNotFoundError("Missing cached Colombia EVA files; run with --fetch first.")

    adm2 = gpd.read_file(adm2_path).to_crs("EPSG:32618")
    adm2["muni_norm"] = adm2["shapeName"].map(_norm_txt)
    sub_gpkg = gpd.read_file(C.ROOT / "data" / "raw_uppermagdalena_colombia" / "basin_subbasins.gpkg").to_crs("EPSG:32618")
    sub_gpkg["subbasin_id"] = sub_gpkg["subbasin_id"].astype(str)

    ov = gpd.overlay(adm2[["shapeID", "shapeName", "muni_norm", "geometry"]], sub_gpkg[["subbasin_id", "geometry"]], how="intersection")
    ov["overlap_km2"] = ov.geometry.area / 1e6
    ov = ov[ov["overlap_km2"] >= 5.0].copy()
    ov["wt"] = ov["overlap_km2"] / ov.groupby("shapeID")["overlap_km2"].transform("sum")

    sy = pd.read_csv(C.ROOT / "results" / "upper_magdalena_colombia" / "subbasin_year_panel.csv", dtype={"subbasin_id": str})
    sy = sy.sort_values(["subbasin_id", "year"]).copy()
    for k in range(max_lag + 1):
        sy[f"A_L{k}"] = sy.groupby("subbasin_id")["agro_cover_share"].shift(k)
    sy["A_F1"] = sy.groupby("subbasin_id")["agro_cover_share"].shift(-1)
    sy["A_F2"] = sy.groupby("subbasin_id")["agro_cover_share"].shift(-2)

    m = ov[["shapeID", "shapeName", "muni_norm", "subbasin_id", "wt"]].merge(sy, on="subbasin_id", how="inner")
    wcols = ["agro_cover_share", "spei_12", "precip_mm", "pet_mm", "A_F1", "A_F2"] + [f"A_L{k}" for k in range(max_lag + 1)]
    for c in wcols:
        m[c] = m[c] * m["wt"]
    muni_yr = m.groupby(["shapeID", "shapeName", "muni_norm", "year"], as_index=False)[wcols].sum(min_count=1)
    for k in range(max_lag + 1):
        vw = m.loc[m[f"A_L{k}"].notna()].groupby(["shapeID", "year"])["wt"].sum().rename(f"_w{k}").reset_index()
        muni_yr = muni_yr.merge(vw, on=["shapeID", "year"], how="left")
        muni_yr[f"A_L{k}"] = muni_yr[f"A_L{k}"] / muni_yr[f"_w{k}"]
        muni_yr.drop(columns=[f"_w{k}"], inplace=True)

    eva = pd.read_csv(eva_path)
    eva["muni_norm"] = eva["municipio"].map(_norm_txt)
    # Harmonize target smallholder/catchment staples & perennial coffee
    target_crops = {"MAIZ": "Maize", "CAFE": "Coffee", "FRIJOL": "Beans", "ARROZ": "Rice"}
    eva["crop_std"] = eva["cultivo"].map(lambda c: next((v for k, v in target_crops.items() if k in str(c)), None))
    eva = eva[eva["crop_std"].notna() & eva["muni_norm"].isin(set(muni_yr["muni_norm"]))].copy()

    # Keep unique Huila/Tolima municipality-crop-year records cleanly
    eva["year"] = eva["year"].astype(int)
    eva_agg = eva.groupby(["muni_norm", "crop_std", "year"], as_index=False).agg(
        yield_t_ha=("yield_t_ha", "mean"),
        area_ha=("area_ha", "sum"),
    )
    # Disambiguate if two departments share a municipality name by picking top-overlap shapeID per muni_norm
    top_shape = ov.groupby(["shapeID", "muni_norm"], as_index=False)["overlap_km2"].sum().sort_values("overlap_km2", ascending=False).drop_duplicates("muni_norm")
    muni_yr = muni_yr.merge(top_shape[["shapeID", "muni_norm"]], on=["shapeID", "muni_norm"], how="inner")

    panel = eva_agg.merge(muni_yr, on=["muni_norm", "year"], how="inner")
    panel = panel[panel["yield_t_ha"] > 0].dropna(subset=[f"A_L{max_lag}", "spei_12"]).copy()
    panel["log_yield"] = np.log(panel["yield_t_ha"])
    panel["entity_id"] = panel["shapeID"] + "_" + panel["crop_std"]
    panel = panel.sort_values(["entity_id", "year"]).reset_index(drop=True)

    est_rows = IOY.estimate_panel_yield_suite(panel, cluster_col="shapeID", max_lag=max_lag, model_prefix="eva")

    out_dir = C.OUT / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(est_rows).to_csv(out_dir / "colombia_eva_yield_estimates.csv", index=False)
    summary = {
        "source": "Colombia EVA (Socrata 2pnw-mmge & uejq-wxrr) + GeoBoundaries COL ADM2",
        "basin": "upper_magdalena_colombia",
        "departments": ["Huila", "Tolima"],
        "n_municipalities": int(panel["shapeID"].nunique()),
        "crops": sorted(panel["crop_std"].unique().tolist()),
        "n_obs": int(len(panel)),
        "year_range": [int(panel["year"].min()), int(panel["year"].max())],
        "estimates": est_rows,
    }
    (out_dir / "colombia_eva_yield_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Document microdata GPS governance boundary transparently
    gov = {
        "open_aggregates_executed": [
            "HarvestStat Africa v1.2 (23 Kenyan counties intersecting Nzoia & Upper Tana, 2010-2023)",
            f"Colombia EVA (2pnw-mmge & uejq-wxrr, {summary['n_municipalities']} Upper Magdalena municipalities, {summary['year_range'][0]}-{summary['year_range'][1]})",
        ],
        "rhomis_audit": {
            "doi": "10.7910/DVN/WS38SA",
            "public_file": "indicator_data.tab (16.46 MB, unrestricted)",
            "spatial_resolution": "Country ISO code only (46 columns; no GPS/district fields in public release)",
        },
        "lsms_isa_audit": {
            "zenodo_record": "14040658",
            "privacy_boundary": "Public harmonization scripts omit household GPS coordinates; requires World Bank Microdata Library authorization",
            "adapter_status": "5 km GPS displacement adapter (cli.py ingest-lsms) verified on 144-household-year three-wave synthetic test",
        },
    }
    (out_dir / "open_microdata_governance_audit.json").write_text(json.dumps(gov, indent=2), encoding="utf-8")
    print(
        f"  [COL EVA] {summary['n_obs']} muni-crop-years across {summary['n_municipalities']} municipalities "
        f"({summary['year_range'][0]}-{summary['year_range'][1]}) -> colombia_eva_yield_summary.json"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="Fetch & cache Colombia EVA + ADM2 GeoJSON")
    args = ap.parse_args()
    if args.fetch:
        fetch_colombia_eva_cache(force=False)
    run_colombia_eva_benchmark()
