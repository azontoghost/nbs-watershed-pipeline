"""End-to-End Orchestrator for the Polyglot NbS Pipeline (Python + Stata + R).

Supports:
  - data_mode: synthetic   -> full 9-stage digital-twin SBC + Stata/open-source econometrics + R + portfolio
  - data_mode: real_hydro  -> real catchment hydrology + Stata/open-source spillover/threshold + R + portfolio
  - --config <path>        -> specify run manifest (default config/run_config.yaml)
  - --snapshot <name>      -> archive validated outputs into results/<name>/
  - --opensource-econ      -> force Python open-source econometric engine instead of Stata
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
import common as C


def run_stage(cmd: list[str], stage_name: str, env=None) -> None:
    print(f"\n=======================================================")
    print(f" [RUNNING] {stage_name}")
    print(f" Command: {' '.join(cmd)}")
    print(f"=======================================================")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Stage '{stage_name}' failed with exit code {res.returncode}")
    print(f" [SUCCESS] {stage_name} completed in {dt:.1f}s")


def run_stata_do(do_name: str, stata_exe: str) -> None:
    print(f"\n=======================================================")
    print(f" [RUNNING] Stata Stage: {do_name}")
    print(f"=======================================================")
    t0 = time.time()
    do_path = f"stata/{do_name}.do"
    log_path = ROOT / f"{do_name}.log"
    if log_path.exists():
        log_path.unlink()
    cmd = [stata_exe, "/e", "do", do_path]
    subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0
    if log_path.exists():
        log_content = log_path.read_text(encoding="utf-8", errors="replace")
        for line in log_content.splitlines():
            s = line.strip()
            if s.startswith("r(") and s.endswith(");"):
                print(log_content[-2000:])
                raise RuntimeError(f"Stata error encountered in {do_path}: {s}")
    print(f" [SUCCESS] Stata {do_name} completed in {dt:.1f}s")


def save_snapshot(name: str) -> None:
    dest = ROOT / "results" / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for folder in [ROOT / "data" / "interim", ROOT / "data" / "processed"]:
        for f in folder.glob("*"):
            if f.is_file() and f.suffix in {".csv", ".json"}:
                shutil.copy2(f, dest / f.name)
    fig_dest = dest / "figures"
    fig_dest.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "outputs" / "figures").glob("*.png"):
        shutil.copy2(f, fig_dest / f.name)
    for extra in [ROOT / "data" / "raw" / "ingestion_manifest.json",
                  ROOT / "data" / "raw" / "ground_truth.csv",
                  ROOT / "outputs" / "dashboard.html"]:
        if extra.exists():
            shutil.copy2(extra, dest / extra.name)
    print(f"  [SNAPSHOT] Saved all artifacts to {dest.relative_to(ROOT)}")


def clean_stale_interim() -> None:
    for p in (ROOT / "data" / "interim").glob("*"):
        if p.is_file():
            p.unlink()
    for p in (ROOT / "data" / "processed").glob("*"):
        if p.is_file():
            p.unlink()


def main():
    ap = argparse.ArgumentParser(description="Run Polyglot NbS Watershed Pipeline")
    ap.add_argument("--config", default="config/run_config.yaml")
    ap.add_argument("--snapshot", default=None, help="Copy validated outputs to results/<snapshot>/")
    ap.add_argument("--opensource-econ", action="store_true", help="Force Python open-source econometrics instead of Stata")
    args = ap.parse_args()

    cfg_path = str((ROOT / args.config).resolve()) if not Path(args.config).is_absolute() else args.config
    cfg = C.load_config(cfg_path)
    mode = cfg.get("data_mode", "synthetic")
    stata_exe = os.environ.get("NBS_STATA", cfg.get("stata_exe", "C:/Program Files/Stata17/StataMP-64.exe"))
    rscript_exe = os.environ.get("NBS_RSCRIPT", cfg.get("rscript_exe", "C:/Program Files/R/R-4.5.2/bin/Rscript.exe"))
    use_stata = (not args.opensource_econ) and Path(stata_exe).exists()

    print(f"Initiating Polyglot NbS Pipeline (Run ID: {cfg['run_id']}, mode={mode}, econ={'Stata' if use_stata else 'Python'})")
    clean_stale_interim()

    # 1. Python Simulation / Landscape Preparation
    if mode == "synthetic":
        run_stage([sys.executable, "python/00_synth_world.py", "--config", cfg_path], "00: Synthetic World & Truth Generation")
    else:
        print(f"  data_mode={mode} -> skipping Stage 00 (using real catchment data in data/raw/)")
    run_stage([sys.executable, "python/01_build_network.py", "--config", cfg_path], "01: HydroBASINS Network Topology & Drainage Graph")
    run_stage([sys.executable, "python/02_extract_forcing.py", "--config", cfg_path], "02: Climate, Soil & Canopy Forcing Extraction")
    run_stage([sys.executable, "python/03_sim_water_tipping.py", "--config", cfg_path], "03: Coupled Water-Canopy Tipping Simulator")

    print("\n--- Validating Handoff A (Python -> Stata) ---")
    df_sb = C.read_contract("subbasin_year_panel", cfg)
    print(f"  subbasin_year_panel: {len(df_sb):,} rows (VALID)")
    if (ROOT / "data" / "interim" / "cluster_year_panel.csv").exists():
        df_cl = C.read_contract("cluster_year_panel", cfg)
        print(f"  cluster_year_panel:  {len(df_cl):,} rows (VALID)")

    # 2. Causal & Threshold Econometrics
    if use_stata:
        run_stata_do("04_prep_panel", stata_exe)
        if mode == "synthetic" or (ROOT / "data" / "raw" / "household_panel.csv").exists():
            run_stata_do("05_est_dl_panel", stata_exe)
        run_stata_do("06_est_spillover_threshold", stata_exe)
    else:
        run_stage([sys.executable, "python/opensource_econometrics.py", "--config", cfg_path], "04-06: Open-Source Econometric Engine")

    print("\n--- Validating Handoff B (Econometrics -> R) ---")
    df_est = C.read_contract("stata_estimates", cfg)
    print(f"  stata_estimates: {len(df_est):,} rows (VALID)")
    if (ROOT / "data" / "interim" / "panel_residuals.csv").exists():
        df_res = C.read_contract("panel_residuals", cfg)
        print(f"  panel_residuals: {len(df_res):,} rows (VALID)")

    # 3. R Spatial Hierarchy & Figures 1-3
    run_stage([rscript_exe, "r/07_spatial_hierarchy.R", "--config", cfg_path], "07: R Bayesian Hierarchical & Regime-Shift Synthesis")
    run_stage([rscript_exe, "r/08_tradeoff_figures.R", "--config", cfg_path], "08: R Publication-Grade Figure Generation")

    # 4. Python Portfolio Optimization & Figure 4
    run_stage([sys.executable, "python/09_portfolio_optimization.py", "--config", cfg_path], "09: Python Spatial Portfolio Optimization")
    run_stage([rscript_exe, "r/plot_fig4.R", "--config", cfg_path], "09b: Pareto Frontier Figure Generation")

    if args.snapshot:
        save_snapshot(args.snapshot)

    print("\n=======================================================")
    print(f" PIPELINE COMPLETED SUCCESSFULLY ({cfg['run_id']})")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
