# Watershed & Riparian Agroforestry Buffering (NbS Polyglot Pipeline)

[![Deploy Interactive Explorer](https://github.com/azontoghost/nbs-watershed-pipeline/actions/workflows/deploy-pages.yml/badge.svg)](https://azontoghost.github.io/nbs-watershed-pipeline/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24972692.svg)](https://doi.org/10.5281/zenodo.24972692)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Live Interactive Explorer:** **[Launch the Multi-Basin NbS Policy Dashboard](https://azontoghost.github.io/nbs-watershed-pipeline/)** *(automatically deployed from `main` via GitHub Actions Pages across Nzoia, Upper Tana, Esla-Duero, Upper Magdalena, and the Synthetic Benchmark)*.

A complete, reproducible research pipeline combining **Python**, **Stata**, and **R** to resolve three central bottlenecks in watershed Nature-based Solutions (NbS):
1. **Unmodeled spatio-temporal trade-offs** (wet-season flood attenuation vs. dry-season low-flow deficits).
2. **Weak causal identification & lagged socio-ecological dynamics** (delayed canopy maturation & drought insurance interactions).
3. **Non-linear tipping points & regime shifts** (critical tree-density thresholds where transpirative water uptake collapses baseflow).

---

## Architecture & Scientific Division of Labor

```
                                  +------------------------------------+
                                  |      config/run_config.yaml        |
                                  |  (Shared Run Manifest & Constants) |
                                  +-----------------+------------------+
                                                    |
                   =================================+=================================
                   |                                |                                |
       [ 1. Python Engine ]                 [ 2. Stata Engine ]             [ 3. R Analytics ]
  - HydroBASINS Network Graph          - Distributed Lag Panel FE       - Gibbs Bayesian Hierarchy
  - Instantaneous Routing U            - Shock Interactions (AxS)       - Parameter Uncertainty
  - Monthly Water Balance Sim          - Sun-Abraham Event Studies      - Regime Risk Probabilities
  - Tipping Calibration (tau, gamma)   - Hansen Threshold Grid Scan     - Publication Vector Plots
  - Multi-Objective Portfolio          - Strict Cluster SE (G-1)
                   |                                |                                |
                   v                                v                                v
       data/interim/*panel.csv            data/interim/*estimates.csv       outputs/figures/*.png
       (Strict Contract Handoff A)        (Strict Contract Handoff B)       data/processed/*.csv
```

### Role Division & Contracts

| Language | Primary Module | Scientific Role & Key Output | Strict Data Contract |
|:---|:---|:---|:---|
| **Python** | `python/00_synth_world.py`<br>`python/01_build_network.py`<br>`python/02_extract_forcing.py`<br>`python/03_sim_water_tipping.py` | Spatial network topology, climate forcing, hydrological water balance simulation, tipping calibration, scenario generation. | **Handoff A**:<br>`subbasin_year_panel.csv`<br>`cluster_year_panel.csv` |
| **Stata** | `stata/04_prep_panel.do`<br>`stata/05_est_dl_panel.do`<br>`stata/06_est_spillover_threshold.do` | Micro-econometric identification, panel fixed effects, distributed lags ($\beta_k$), shock interactions ($\lambda_k$), threshold regression ($\tau$). | **Handoff B**:<br>`stata_estimates.csv`<br>`panel_residuals.csv`<br>`threshold_profile.csv` |
| **R** | `r/07_spatial_hierarchy.R`<br>`r/08_tradeoff_figures.R`<br>`r/plot_fig4.R` | Bayesian hierarchical MCMC on FWL residuals, terrain moderation ($\kappa$), regime-shift risk propagation, publication-grade figures. | `hierarchy_summary.csv`<br>`posterior_tradeoffs.csv`<br>`fig1`–`fig4` |
| **Python** | `python/09_portfolio_optimization.py` | Multi-objective knapsack & Pareto frontier over spatial budget and low-flow safety constraints. | `portfolio_solutions.csv`<br>`portfolio_selection.csv` |

---

## Testable Hypotheses Evaluated

* **H1 (Delayed Socio-Ecological Buffering):** Agroforestry canopy expansion increases smallholder agricultural yields and drought resilience only after a multi-year maturation delay ($k \ge 3$ years) as root systems and soil organic matter establish.
* **H2 (Upstream–Downstream Trade-Off & Tipping Threshold):** Upstream riparian buffering consistently dampens downstream flood peaks; however, beyond a critical canopy density threshold ($\tau \approx 0.55$), excessive evapotranspiration causes a non-linear drop in dry-season baseflow.
* **H3 (Shock-Conditioned Climate Resilience):** The marginal protective value of mature agroforestry ($\lambda_k$) is disproportionately larger during acute precipitation deficits ($\text{SPEI} < -1.5$), providing vital ecological insurance against climate shocks.

---

## Directory Structure

```
nbs-watershed-pipeline/
├── config/
│   ├── run_config.yaml              # Master parameters, bounds, seeds, and paths
│   └── contracts.json               # Schemas, types, keys, and boundary constraints
├── data/
│   ├── raw/                         # Raw spatial terrain, climate, and household panel data
│   ├── interim/                     # Validated cross-language handoffs (Handoff A & B)
│   └── processed/                   # Model-ready analytical tables & posterior summaries
├── python/
│   ├── common.py                    # Contract validation, config parsing, network matrix algebra
│   ├── hydro_model.py               # Coupled sub-basin water-balance & tipping physics
│   ├── 00_synth_world.py            # Digital-twin landscape generator with known ground truth
│   ├── 01_build_network.py          # HydroBASINS graph & upstream drainage matrix U
│   ├── 02_extract_forcing.py        # Climate forcing, SPEI, and cluster-buffer aggregation
│   ├── 03_sim_water_tipping.py      # Simulator calibration (MAP tau) & scenario effects
│   └── 09_portfolio_optimization.py # Multi-objective Pareto knapsack optimizer
├── stata/
│   ├── _helpers.do                  # Clustered postfile macros and CI utilities
│   ├── 04_prep_panel.do             # Merges Handoff A with household panel; lags & event time
│   ├── 05_est_dl_panel.do           # Distributed-lag, shock-interaction & event-study models
│   └── 06_est_spillover_threshold.do# Upstream spillover & Hansen threshold regression
├── r/
│   ├── common.R                     # Standalone flat-YAML parser and configuration loader
│   ├── 07_spatial_hierarchy.R       # Gibbs sampler for sub-basin slope heterogeneity
│   ├── 08_tradeoff_figures.R        # Publication figures (Fig 1: Lags, Fig 2: Tau, Fig 3: Terrain)
│   └── plot_fig4.R                  # Figure 4: Multi-objective Pareto frontier
├── outputs/
│   └── figures/                     # 300 DPI publication-ready figures
├── run_pipeline.py                  # End-to-end Python orchestrator with boundary checks
├── verify_recovery.py               # Simulation-based calibration & parameter recovery auditor
└── Makefile                         # GNU Make target runner
```

---

## How to Run

### Requirements
- **Python 3.10+** — Pinned packages in `requirements.txt` (`pip install -r requirements.txt`)
- **Stata 17+** (Stata-MP/SE, with contract-identical open-source fallback in `python/opensource_econometrics.py`)
- **R 4.2+** (`r/session_manifest.txt`, verified with R 4.5.2 base + `MASS`)

### 1. Single-Command Open-Science Replication
Rebuild all verified cross-biome synthesis tables, CAMELS-ES gauge benchmarks, open yield models (Kenya HarvestStat & Colombia EVA), peer-review robustness checks, 300 DPI editorial figures, and the 5-snapshot interactive explorer (`outputs/dashboard.html`) from archived snapshots:
```bash
python reproduce_all.py --fast-archived
# Or via GNU Make:
make reproduce-archived
```
To regenerate the entire synthetic Simulation-Based Calibration digital twin and verify exact estimator recovery first:
```bash
python reproduce_all.py --full-sbc
```

### 2. Multi-Biome Catchments & Open-Data Provenance
Four contrasting catchments across three continents (`config/*.yaml`) are calibrated and archived under `results/`:
- **Nzoia River Basin (Kenya)** — Humid Tropical Highlands (`12,684.2 km2`, 21 sub-basins)
- **Upper Tana River Basin (Kenya)** — Seasonal Semi-Arid Tropics (`26,503.6 km2`, 25 sub-basins)
- **Esla-Duero River Basin (Spain)** — Mediterranean-Continental Temperate (`16,052.8 km2`, 17 sub-basins)
- **Upper Magdalena River Basin (Colombia)** — Andean Montane Tropics (`19,440.8 km2`, 29 sub-basins)

Open data sources: **HydroSHEDS HydroBASINS Level 8**, **Copernicus GLO-30 DEM**, **ISRIC SoilGrids 2.0**, **Open-Meteo ERA5-Land**, **Copernicus GloFAS v4**, **Sentinel-2 10 m Land Cover & MODIS 250 m NDVI**, **CAMELS-ES** (Zenodo `10.5281/zenodo.8428374`), **HarvestStat Africa v1.2**, **Colombia EVA / UPRA**, and **CMIP6 HighResMIP / IPCC AR6** projections. A privacy-compliant drop-in 5 km GPS adapter (`cli.py ingest-lsms`) supports World Bank LSMS-ISA panels.

### 3. Verify Estimator Recovery Against Ground Truth
Audit whether the polyglot estimators correctly recover the simulated digital-twin parameters:
```bash
python verify_recovery.py
```

---

## Publication Figures & Visuals

1. **`fig1`–`fig7` & `graphical_abstract.png`**: 300 DPI publication figures spanning SBC recovery, Nzoia calibration, Hansen thresholds, Pareto frontiers, cross-biome aridity–tipping scaling, CMIP6 warming stress tests, and species carbon/connectivity co-benefits (`python/build_editorial_figures.py`).
2. **`figS1`–`figS3`**: CAMELS-ES in-situ gauge validation & Budyko $\omega$ envelope, individual CMIP6 GCM spread, and MILP weight/carbon-price sensitivity.

---

## Author & Citation

- **Author:** Samuel Asumadu Sarkodie (Corresponding Author)
- **Affiliation:** Independent Researcher
- **Email:** [asumadusarkodiesamuel@yahoo.com](mailto:asumadusarkodiesamuel@yahoo.com)
- **ORCID:** [https://orcid.org/0000-0001-5035-5983](https://orcid.org/0000-0001-5035-5983)
- **Citation File:** [`CITATION.cff`](CITATION.cff)
- **Zenodo Archive (v1.0.0):** [https://doi.org/10.5281/zenodo.24972692](https://doi.org/10.5281/zenodo.24972692) (all versions: [10.5281/zenodo.24972691](https://doi.org/10.5281/zenodo.24972691))

If you use this software or interactive explorer, please cite the Zenodo archive:

> Sarkodie, S. A. (2026). *Non-Linear Tipping Points, Delayed Causal Dynamics, and Climate-Robust Portfolios in Watershed Nature-Based Solutions* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24972692

```bibtex
@software{sarkodie2026watershednbs,
  author  = {Sarkodie, Samuel Asumadu},
  title   = {Non-Linear Tipping Points, Delayed Causal Dynamics, and Climate-Robust Portfolios in Watershed Nature-Based Solutions},
  year    = {2026},
  version = {v1.0.0},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.24972692},
  url     = {https://doi.org/10.5281/zenodo.24972692}
}
```
