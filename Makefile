PY := python
R  := "C:/Program Files/R/R-4.5.2/bin/Rscript.exe"
STATA := "C:/Program Files/Stata17/StataMP-64.exe"

INTERIM := data/interim
PROCESSED := data/processed
OUT := outputs

.PHONY: all clean test-recovery reproduce-archived reproduce-full

all: $(OUT)/figures/fig4_pareto_portfolio_frontier.png

reproduce-archived:
	$(PY) reproduce_all.py --fast-archived

reproduce-full:
	$(PY) reproduce_all.py --full-sbc

# Stage 00 - 03: Python Spatial & Hydrological Simulation
$(INTERIM)/subbasin_year_panel.csv: python/00_synth_world.py python/01_build_network.py python/02_extract_forcing.py python/03_sim_water_tipping.py config/run_config.yaml
	$(PY) python/00_synth_world.py
	$(PY) python/01_build_network.py
	$(PY) python/02_extract_forcing.py
	$(PY) python/03_sim_water_tipping.py

# Stage 04 - 06: Stata Panel Preparation & Causal Econometrics
$(INTERIM)/stata_estimates.csv: $(INTERIM)/subbasin_year_panel.csv stata/04_prep_panel.do stata/05_est_dl_panel.do stata/06_est_spillover_threshold.do
	$(STATA) /e do stata/04_prep_panel.do
	$(STATA) /e do stata/05_est_dl_panel.do
	$(STATA) /e do stata/06_est_spillover_threshold.do

# Stage 07 - 08: R Bayesian Hierarchy & Publication Visuals
$(OUT)/figures/fig1_maturation_dynamics.png: $(INTERIM)/stata_estimates.csv r/07_spatial_hierarchy.R r/08_tradeoff_figures.R
	$(R) r/07_spatial_hierarchy.R
	$(R) r/08_tradeoff_figures.R

# Stage 09: Python Portfolio Optimization & Frontier Plot
$(OUT)/figures/fig4_pareto_portfolio_frontier.png: $(OUT)/figures/fig1_maturation_dynamics.png python/09_portfolio_optimization.py r/plot_fig4.R
	$(PY) python/09_portfolio_optimization.py
	$(R) r/plot_fig4.R

pipeline:
	$(PY) run_pipeline.py

clean:
	rm -f $(INTERIM)/*.csv $(INTERIM)/*.dta $(PROCESSED)/*.csv $(PROCESSED)/*.dta $(OUT)/figures/*.png *.log
