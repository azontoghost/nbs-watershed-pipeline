"""Command-Line Interface and External Data Ingestion Engine for NbS Watershed Pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
import common as C
import ingest_basin as IB
import ingest_lsms as IL
import validate_gauges as VG


def validate_config_bounds(cfg: dict) -> list[str]:
    """Strict scientific validation of configuration bounds and Stata macro-name limits."""
    errors = []
    for k in cfg:
        if len(k) > 32:
            errors.append(f"Config key '{k}' exceeds Stata's 32-character global macro limit")

    for key in ["tipping_canopy_share_default", "synth_gauged_share", "sim_quickflow_frac", "portfolio_max_regime_prob"]:
        val = cfg.get(key)
        if val is not None and not (0.0 <= float(val) <= 1.0):
            errors.append(f"Config '{key}' = {val} out of valid unit range [0, 1]")

    for key in ["portfolio_cost_usd_per_ha", "sim_kc_base", "sim_kc_tree", "sim_kc_excess", "sim_phi1", "sim_phi2"]:
        val = cfg.get(key)
        if val is not None and float(val) < 0.0:
            errors.append(f"Config '{key}' = {val} must be non-negative")

    if cfg.get("first_year") and cfg.get("last_year") and cfg["first_year"] >= cfg["last_year"]:
        errors.append(f"first_year ({cfg['first_year']}) must precede last_year ({cfg['last_year']})")

    return errors


def cmd_validate(args):
    cfg = C.load_config(args.config)
    errs = validate_config_bounds(cfg)
    if errs:
        print("[FAILED] Configuration Validation Errors:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print(f"[OK] Configuration '{args.config}' is physically valid and internally consistent.")


def cmd_ingest(args):
    IB.ingest_basin(
        basin_id=args.basin_id,
        region=args.region,
        outlet_lat=args.outlet_lat,
        outlet_lon=args.outlet_lon,
        crs_projected=args.crs,
        continent=args.continent,
    )


def cmd_ingest_lsms(args):
    IL.ingest_lsms_panel(
        country=args.country,
        lsms_dir=Path(args.lsms_dir),
        buffer_km=args.buffer_km,
    )


def cmd_validate_gauges(args):
    import json
    if args.gauge_dir:
        res = VG.validate_custom_gauge_dir(args.basin or "nzoia_lake_victoria", Path(args.gauge_dir))
    else:
        res = VG.audit_water_balance_closure(
            ["nzoia_lake_victoria", "upper_tana_kenya", "duero_spain", "upper_magdalena_colombia"]
        )
    print(json.dumps(res, indent=2))


def main():
    parser = argparse.ArgumentParser(description="NbS Watershed Research CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    v_parser = subparsers.add_parser("validate", help="Validate run_config.yaml parameters and bounds")
    v_parser.add_argument("--config", default="config/run_config.yaml", help="Path to YAML configuration")
    v_parser.set_defaults(func=cmd_validate)

    i_parser = subparsers.add_parser("ingest", help="Ingest real satellite and hydrographic data for a basin")
    i_parser.add_argument("--basin-id", required=True, help="Preset (Nzoia_LakeVictoria, GreatRuaha_Tanzania, Guadalquivir_Spain, UpperMagdalena_Colombia, UpperTana_Kenya) or custom name")
    i_parser.add_argument("--region", default=None, help="Geographical region or country label")
    i_parser.add_argument("--outlet-lat", type=float, default=None, help="Outlet latitude (for custom basins)")
    i_parser.add_argument("--outlet-lon", type=float, default=None, help="Outlet longitude (for custom basins)")
    i_parser.add_argument("--crs", default=None, help="Projected CRS EPSG code (for custom basins)")
    i_parser.add_argument("--continent", default=None, choices=["af", "eu", "as", "sa", "na", "au"], help="HydroBASINS continent code")
    i_parser.set_defaults(func=cmd_ingest)

    l_parser = subparsers.add_parser("ingest-lsms", help="Harmonize World Bank LSMS-ISA household files to current basin")
    l_parser.add_argument("--country", required=True, choices=["tanzania", "malawi", "uganda", "kenya"])
    l_parser.add_argument("--lsms-dir", required=True, help="Directory with LSMS-ISA .dta/.csv household & geo files")
    l_parser.add_argument("--buffer-km", type=float, default=5.0, help="GPS cluster buffer radius in km")
    l_parser.set_defaults(func=cmd_ingest_lsms)

    g_parser = subparsers.add_parser("validate-gauges", help="Validate GloFAS and simulator against in-situ station CSVs or Budyko audit")
    g_parser.add_argument("--basin", default=None, help="Basin snapshot slug")
    g_parser.add_argument("--gauge-dir", default=None, help="Directory containing stations.csv and <station_id>.csv")
    g_parser.set_defaults(func=cmd_validate_gauges)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
