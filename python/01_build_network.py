"""Stage 01 - drainage network topology (HydroBASINS-style) + Stata config bridge.

Input : data/raw/subbasins.csv  (contract raw_subbasins; produced by Stage 00 or
        python/adapters_real.py::subbasins_from_hydrobasins for real HydroBASINS + DEM + SoilGrids)
Output: data/interim/network.csv, data/interim/upstream_pairs.csv, data/interim/config.do
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C


def main():
    cfg = C.cli_config("Build drainage network")
    C.INTERIM.mkdir(parents=True, exist_ok=True)
    C.write_stata_config(cfg)
    sub = pd.read_csv(C.RAW / "subbasins.csv", dtype={"subbasin_id": str, "downstream_id": str, "region_id": str})
    errs = C.validate_frame(sub, "raw_subbasins")
    if errs:
        raise ValueError("\n".join(errs))
    ids = list(sub["subbasin_id"])
    U = C.upstream_matrix(ids, list(sub["downstream_id"]))   # raises on cycles / dangling links
    area = sub["area_km2"].to_numpy()
    n_up = U.sum(axis=1).astype(int) - 1
    depth = U.sum(axis=0).astype(int) - 1                       # number of sub-basins downstream
    order = np.argsort(-depth, kind="stable")                   # headwaters first
    topo = np.empty(len(ids), int)
    topo[order] = np.arange(len(ids))
    net = sub.assign(run_id=cfg["run_id"], topo_order=topo, depth=depth, n_upstream=n_up,
                     is_headwater=(n_up == 0).astype(int), up_area_km2=U @ area)
    C.write_contract(net, "network", cfg)
    bi, ji = np.nonzero(U)
    pairs = pd.DataFrame({"subbasin_id": np.array(ids)[bi], "upstream_id": np.array(ids)[ji]})
    C.write_contract(pairs, "upstream_pairs", cfg)
    print(f"  {len(ids)} sub-basins, {int((sub.downstream_id == 'SINK').sum())} outlets, max depth {depth.max()}")


if __name__ == "__main__":
    main()
