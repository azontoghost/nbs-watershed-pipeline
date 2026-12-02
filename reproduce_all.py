"""Single-Command Open-Science Replication Capsule.

Modes:
  --fast-archived  Validate all 5 basin/benchmark manifests and deterministically
                   rebuild cross-biome synthesis, in-situ gauge validation,
                   open crop-yield panels (Kenya HarvestStat + Colombia EVA),
                   peer-review robustness suite, manuscript tables, 300 DPI
                   editorial figures, and the multi-basin interactive dashboard
                   directly from archived snapshots and cached open datasets.
  --full-sbc       Also regenerate the synthetic digital twin end-to-end and
                   verify exact Simulation-Based Calibration parameter recovery
                   (temporarily stages data/raw_synthetic without modifying raw archives).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str], label: str) -> None:
    print(f"\n[REPRODUCE] {label}: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {res.returncode}")


def validate_all_configs() -> None:
    for cfg in [
        "config/run_config.yaml",
        "config/nzoia_lake_victoria.yaml",
        "config/upper_tana_kenya.yaml",
        "config/duero_spain.yaml",
        "config/upper_magdalena_colombia.yaml",
    ]:
        _run([sys.executable, "cli.py", "validate", "--config", cfg], f"Validate {cfg}")


def run_archived_rebuild() -> None:
    validate_all_configs()
    _run([sys.executable, "python/cross_biome_synthesis.py"], "Cross-biome synthesis")
    _run([sys.executable, "cli.py", "validate-gauges"], "Budyko closure + CAMELS-ES gauge validation")
    _run([sys.executable, "python/ingest_open_yields.py"], "HarvestStat Africa (Kenya) yield regressions")
    col_cache = ROOT / "data" / "cache" / "colombia_eva" / "eva_huila_tolima.csv"
    if col_cache.exists():
        _run([sys.executable, "python/ingest_colombia_eva.py"], "Colombia EVA (Upper Magdalena) yield regressions")
    gcm_cache = ROOT / "data" / "cache" / "cmip6_gcm_deltas.json"
    if gcm_cache.exists():
        _run([sys.executable, "python/run_robustness_suite.py"], "Peer-review robustness & multi-GCM suite")
    _run([sys.executable, "python/build_manuscript_tables.py"], "Verified main & supplementary tables")
    _run([sys.executable, "python/build_editorial_figures.py"], "300 DPI luxury editorial figures")
    _run([sys.executable, "python/generate_dashboard.py"], "Multi-basin interactive explorer")
    print("\n[REPRODUCE] Archived replication completed cleanly.")


def run_full_sbc() -> None:
    syn_dir = ROOT / "data" / "raw_synthetic"
    raw_dir = ROOT / "data" / "raw"
    raw_bak = ROOT / "data" / "_raw_backup_tmp"
    if raw_dir.exists():
        if raw_bak.exists():
            shutil.rmtree(raw_bak)
        shutil.copytree(raw_dir, raw_bak)
    try:
        shutil.copytree(syn_dir, raw_dir, dirs_exist_ok=True)
        _run([sys.executable, "run_pipeline.py", "--config", "config/run_config.yaml", "--snapshot", "synthetic_sbc"], "Synthetic SBC pipeline")
        _run([sys.executable, "verify_recovery.py"], "Verify SBC parameter recovery")
    finally:
        if raw_bak.exists():
            shutil.rmtree(raw_dir)
            raw_bak.rename(raw_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Open-science single-command replication runner")
    ap.add_argument("--fast-archived", action="store_true", help="Rebuild all outputs from archived basin snapshots")
    ap.add_argument("--full-sbc", action="store_true", help="Run full synthetic SBC recovery before archived rebuild")
    args = ap.parse_args()
    if not args.fast_archived and not args.full_sbc:
        args.fast_archived = True
    if args.full_sbc:
        run_full_sbc()
    run_archived_rebuild()
