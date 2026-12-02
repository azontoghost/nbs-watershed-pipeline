"""Shared utilities for the Python stages: config, data contracts, network algebra, table IO."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

_LINE = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*(.*)$")


# --------------------------------------------------------------------------- config
def _strip_comment(s: str) -> str:
    out, q = [], None
    for ch in s:
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#":
            break
        out.append(ch)
    return "".join(out).strip()


def _scalar(tok: str):
    tok = tok.strip()
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
        return tok[1:-1]
    low = tok.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "~", ""):
        return None
    try:
        return int(tok)
    except ValueError:
        pass
    try:
        return float(tok)
    except ValueError:
        return tok


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "run_config.yaml"
    cfg: dict = {}
    for n, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = _strip_comment(raw)
        if not line:
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"{path}:{n}: only flat `key: value` YAML is supported: {raw!r}")
        k, v = m.group(1), m.group(2).strip()
        if v.startswith("[") and v.endswith("]"):
            cfg[k] = [_scalar(t) for t in v[1:-1].split(",") if t.strip()]
        else:
            cfg[k] = _scalar(v)
    return cfg


def cli_config(description: str) -> dict:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(ROOT / "config" / "run_config.yaml"))
    args = ap.parse_args()
    return load_config(args.config)


def write_stata_config(cfg: dict, path: Path = INTERIM / "config.do") -> None:
    """Expose the run manifest to Stata as globals (Stata has no YAML reader)."""
    lines = ["* AUTO-GENERATED from config/run_config.yaml by python/01_build_network.py - do not edit"]
    for k, v in cfg.items():
        if len(k) > 32:
            raise ValueError(f"config key '{k}' exceeds Stata's 32-character macro-name limit")
        if isinstance(v, list):
            v = " ".join(str(x) for x in v)
        lines.append(f'global {k} "{v}"')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- contracts
def load_contracts() -> dict:
    return json.loads((ROOT / "config" / "contracts.json").read_text(encoding="utf-8"))


def validate_frame(df: pd.DataFrame, name: str, cfg: dict | None = None) -> list[str]:
    """Return a list of contract violations (empty list == valid)."""
    c = load_contracts()[name]
    errs: list[str] = []
    cols = c["columns"]
    missing = [k for k in cols if k not in df.columns]
    if missing:
        errs.append(f"{name}: missing columns {missing}")
        return errs
    for col, spec in cols.items():
        s = df[col]
        typ = spec["type"]
        nn = s.dropna()
        if not spec.get("nullable", False) and s.isna().any():
            errs.append(f"{name}.{col}: {int(s.isna().sum())} nulls but column is non-nullable")
        if typ == "string":
            if len(nn) and not all(isinstance(x, str) for x in nn):
                errs.append(f"{name}.{col}: expected string ids")
            if spec.get("nonempty") and (nn.astype(str).str.len() == 0).any():
                errs.append(f"{name}.{col}: empty strings")
            continue
        num = pd.to_numeric(nn, errors="coerce")
        if num.isna().any():
            errs.append(f"{name}.{col}: non-numeric values")
            continue
        if (num == -9999).any():
            errs.append(f"{name}.{col}: -9999 sentinel found; use explicit nulls")
        if typ == "int" and not np.allclose(num, np.round(num)):
            errs.append(f"{name}.{col}: expected integers")
        if "min" in spec and spec["min"] is not None and (num < spec["min"] - 1e-12).any():
            errs.append(f"{name}.{col}: values below {spec['min']} (min={num.min():.4g})")
        if "max" in spec and spec["max"] is not None and (num > spec["max"] + 1e-12).any():
            errs.append(f"{name}.{col}: values above {spec['max']} (max={num.max():.4g})")
        if "allowed" in spec and not set(num.unique()).issubset(set(spec["allowed"])):
            errs.append(f"{name}.{col}: values outside {spec['allowed']}")
    keys = c.get("keys")
    if keys and df.duplicated(keys).any():
        errs.append(f"{name}: {int(df.duplicated(keys).sum())} duplicate key rows on {keys}")
    if cfg and "run_id" in df.columns and len(df) and (df["run_id"] != cfg["run_id"]).any():
        errs.append(f"{name}: run_id does not match manifest '{cfg['run_id']}'")
    if c.get("min_rows") and len(df) < c["min_rows"]:
        errs.append(f"{name}: only {len(df)} rows (< {c['min_rows']})")
    return errs


def read_contract(name: str, cfg: dict | None = None) -> pd.DataFrame:
    c = load_contracts()[name]
    str_cols = [k for k, v in c["columns"].items() if v["type"] == "string"]
    df = pd.read_csv(ROOT / c["path"], dtype={k: str for k in str_cols}, keep_default_na=True)
    errs = validate_frame(df, name, cfg)
    if errs:
        raise ValueError("Contract violation on read:\n  " + "\n  ".join(errs))
    return df


def write_contract(df: pd.DataFrame, name: str, cfg: dict | None = None) -> Path:
    c = load_contracts()[name]
    ordered = list(c["columns"]) + [k for k in df.columns if k not in c["columns"]]
    df = df[ordered]
    errs = validate_frame(df, name, cfg)
    if errs:
        raise ValueError("Contract violation on write:\n  " + "\n  ".join(errs))
    path = ROOT / c["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.10g", na_rep="")
    try:  # optional columnar mirror (pip install pyarrow); CSV stays the cross-language contract
        import pyarrow  # noqa: F401
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except ImportError:
        pass
    print(f"  wrote {path.relative_to(ROOT)}  ({len(df):,} rows, contract '{name}' OK)")
    return path


# --------------------------------------------------------------------------- network algebra
def upstream_matrix(ids: list[str], downstream: list[str]) -> np.ndarray:
    """U[b, j] = 1 if sub-basin j drains through b (self included)."""
    idx = {s: i for i, s in enumerate(ids)}
    n = len(ids)
    U = np.zeros((n, n))
    for j in range(n):
        cur, seen = j, set()
        while True:
            if cur in seen:
                raise ValueError(f"cycle in drainage network at {ids[cur]}")
            seen.add(cur)
            U[cur, j] = 1.0
            d = downstream[cur]
            if d in (None, "SINK", "", "0") or (isinstance(d, float) and np.isnan(d)):
                break
            if d not in idx:
                raise ValueError(f"downstream id {d} of {ids[cur]} not in network")
            cur = idx[d]
    return U


def spei_like(annual: pd.DataFrame) -> pd.Series:
    """Standardised annual climatic water balance (P - PET) per sub-basin.

    A transparent SPEI-12 analogue (z-score); swap for a log-logistic SPEI fit with real data.
    """
    bal = annual["precip_mm"] - annual["pet_mm"]
    g = bal.groupby(annual["subbasin_id"])
    return (bal - g.transform("mean")) / g.transform("std")


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))
