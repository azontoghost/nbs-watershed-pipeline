"""Stage 02 - climate forcing, canopy cover, upstream spillover exposure, cluster covariates.

Inputs : data/raw/climate_monthly.csv   (CHIRPS precip + ERA5-Land PET aggregated to sub-basins)
         data/raw/landcover_annual.csv  (Sentinel-2 / Dynamic World riparian+agroforestry canopy share)
         data/raw/program_adoption.csv  (programme start year per sub-basin; empty = never)
         data/raw/gauge_obs.csv         (GRDC / GloFAS low & peak flow at gauged outlets)
         data/raw/clusters.csv, data/raw/cluster_cover_annual.csv
             (LSMS cluster 5-km buffers *clipped to the HydroBASINS polygon* - see adapters_real.py)
Outputs: data/interim/forcing_subbasin_year.csv (internal), data/interim/cluster_year_panel.csv (Handoff A)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C


def main():
    cfg = C.cli_config("Extract forcing and exposure")
    net = C.read_contract("network", cfg)
    ids = list(net["subbasin_id"])
    years = np.arange(cfg["first_year"], cfg["last_year"] + 1)

    clim = pd.read_csv(C.RAW / "climate_monthly.csv", dtype={"subbasin_id": str})
    clim = clim[clim.year.between(years[0], years[-1])]
    counts = clim.groupby(["subbasin_id", "year"]).size()
    if (counts != 12).any():
        raise ValueError("climate_monthly.csv must have exactly 12 months per sub-basin-year")
    ann = clim.groupby(["subbasin_id", "year"], as_index=False)[["precip_mm", "pet_mm"]].sum()
    ann[cfg["climate_shock_metric"]] = C.spei_like(ann)

    cov = pd.read_csv(C.RAW / "landcover_annual.csv", dtype={"subbasin_id": str})
    df = ann.merge(cov, on=["subbasin_id", "year"], how="left", validate="1:1")
    if df["agro_cover_share"].isna().any():
        raise ValueError("landcover_annual.csv does not cover every sub-basin-year")

    # flow-network exposure: strictly-upstream and upstream-inclusive area-weighted canopy share
    U = C.upstream_matrix(ids, list(net["downstream_id"]))
    area = net["area_km2"].to_numpy()
    Ast = df.pivot(index="year", columns="subbasin_id", values="agro_cover_share")[ids].to_numpy()
    Us = U - np.eye(len(ids))
    up_area = Us @ area
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.where(up_area > 0, (Ast * area) @ Us.T / up_area, np.nan)
    contrib = (Ast * area) @ U.T / (U @ area)
    expo = pd.DataFrame({"year": np.repeat(years, len(ids)), "subbasin_id": np.tile(ids, len(years)),
                         "up_agro_cover_share": up.ravel(), "contrib_agro_cover_share": contrib.ravel()})
    df = df.merge(expo, on=["subbasin_id", "year"], validate="1:1")

    adopt = pd.read_csv(C.RAW / "program_adoption.csv", dtype={"subbasin_id": str})
    df = df.merge(adopt, on="subbasin_id", how="left", validate="m:1")
    gauge = pd.read_csv(C.RAW / "gauge_obs.csv", dtype={"subbasin_id": str})
    df = df.merge(gauge, on=["subbasin_id", "year"], how="left", validate="1:1")
    df["gauged"] = df["subbasin_id"].isin(gauge["subbasin_id"]).astype(int)
    static = net[["subbasin_id", "downstream_id", "region_id", "area_km2", "mean_slope_deg", "mean_twi",
                  "soil_smax_mm"]]
    df = df.merge(static, on="subbasin_id", validate="m:1")
    df.insert(0, "run_id", cfg["run_id"])
    out = C.INTERIM / "forcing_subbasin_year.csv"
    df.to_csv(out, index=False, float_format="%.10g")
    print(f"  wrote {out.relative_to(C.ROOT)} ({len(df):,} rows)")

    cl_path = C.RAW / "clusters.csv"
    clc_path = C.RAW / "cluster_cover_annual.csv"
    if cl_path.exists() and clc_path.exists():
        cl = pd.read_csv(cl_path, dtype={"cluster_id": str, "subbasin_id": str})
        clc = pd.read_csv(clc_path, dtype={"cluster_id": str})
        cyp = clc.merge(cl, on="cluster_id", how="left", validate="m:1")
        cyp = cyp[cyp.year.between(years[0], years[-1])]
        if not cyp["subbasin_id"].isin(ids).all():
            raise ValueError("clusters.csv references sub-basins absent from the network")
        cyp.insert(0, "run_id", cfg["run_id"])
        C.write_contract(cyp.drop(columns=["buffer_km"], errors="ignore"), "cluster_year_panel", cfg)
    else:
        print("  no clusters.csv found (real_hydro mode) -> skipping cluster_year_panel.csv")


if __name__ == "__main__":
    main()
