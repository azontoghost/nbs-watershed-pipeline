"""Topological Stream Network Distance Matrix Algebra.

Computes exact directed hydrological flow distances, travel times, and upstream dilution
factors across the HydroBASINS network directed acyclic graph (DAG).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_stream_distances(ids: list[str], downstream: list[str], reach_lengths_km: np.ndarray | None = None) -> np.ndarray:
    """Computes D[i, j] = flow distance from sub-basin j downstream to sub-basin i.
    Returns inf if j does not drain to i; 0 if i == j.
    """
    n = len(ids)
    idx = {s: k for k, s in enumerate(ids)}
    if reach_lengths_km is None:
        reach_lengths_km = np.ones(n, dtype=float)
        
    D = np.full((n, n), np.inf, dtype=float)
    for j in range(n):
        cur = j
        dist = 0.0
        seen = set()
        while True:
            if cur in seen:
                raise ValueError(f"Cycle in drainage network at {ids[cur]}")
            seen.add(cur)
            D[cur, j] = dist
            
            d_id = downstream[cur]
            if d_id in (None, "SINK", "", "0") or (isinstance(d_id, float) and np.isnan(d_id)):
                break
            if d_id not in idx:
                break
            
            dist += reach_lengths_km[cur]
            cur = idx[d_id]
            
    return D


def distance_decay_upstream_matrix(D: np.ndarray, halflife_km: float = 50.0) -> np.ndarray:
    """Computes distance-attenuated upstream exposure matrix:
    W_dist[i, j] = exp(-ln(2) * D[i, j] / halflife_km) if D[i, j] < inf else 0.
    """
    decay = np.where(np.isinf(D), 0.0, np.exp(-np.log(2.0) * D / halflife_km))
    return decay
