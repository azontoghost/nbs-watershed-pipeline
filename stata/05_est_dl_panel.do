*! Stage 05 - distributed-lag, shock-interaction, placebo-lead and staggered event-study models
*  H1: maturation lag profile beta_k (and cumulative effects)
*  H3: drought-insurance interactions lambda_k (A_{t-k} x SPEI)
*  Identification: household FE + region-by-year FE, SEs clustered by sub-basin (treatment level);
*  staggered adoption handled with Sun & Abraham (2021) interaction-weighted estimator vs. TWFE.
*  Outputs: data/interim/_est_dl.dta (appended into stata_estimates.csv by Stage 06),
*           data/interim/panel_residuals.csv (Handoff B, for the R hierarchy)
version 17
clear all
set more off
set varabbrev off
quietly do "data/interim/config.do"
quietly do "stata/_helpers.do"
local K = $max_lag_years

use "data/processed/analysis_panel.dta", clear
local evlist : char _dta[evlist]
local has_adopt : char _dta[has_adopt]
if "`has_adopt'" == "" local has_adopt = 0
xtset hh year

local Lvars ""
local LSvars ""
forvalues k = 0/`K' {
    gen double AxS_L`k' = A_L`k' * shock
    local Lvars `Lvars' A_L`k'
    local LSvars `LSvars' AxS_L`k'
}
local X  log_farm_size fert_100kg plot_slope_deg
local FE i.region#i.year
local Y  log_yield_ha

nbs_postfile h "data/interim/_est_dl.dta"

* ---- M1: distributed lag (H1) ----
xtreg `Y' `Lvars' shock `X' `FE', fe vce(cluster sb)
forvalues k = 0/`K' {
    nbs_post h dl_fe `Y' "L`k'.agro_cover_share" `k' `=_b[A_L`k']' `=_se[A_L`k']'
}
nbs_post h dl_fe `Y' "shock" 0 `=_b[shock]' `=_se[shock]'
local cum "A_L0"
forvalues k = 0/`K' {
    if `k' > 0 local cum "`cum' + A_L`k'"
    quietly lincom `cum'
    nbs_post h dl_fe `Y' "cum.agro_cover_share" `k' `=r(estimate)' `=r(se)'
}

* ---- M2: distributed lag x climate shock (H3) ----
xtreg `Y' `Lvars' `LSvars' shock `X' `FE', fe vce(cluster sb)
forvalues k = 0/`K' {
    nbs_post h dl_fe_shock `Y' "L`k'.agro_cover_share" `k' `=_b[A_L`k']' `=_se[A_L`k']'
    nbs_post h dl_fe_shock `Y' "L`k'.agro_cover_share#shock" `k' `=_b[AxS_L`k']' `=_se[AxS_L`k']'
}
nbs_post h dl_fe_shock `Y' "shock" 0 `=_b[shock]' `=_se[shock]'
local cumn "A_L0"
local cumd "A_L0 - 1.5*AxS_L0"
local cuml "AxS_L0"
forvalues k = 0/`K' {
    if `k' > 0 {
        local cumn "`cumn' + A_L`k'"
        local cumd "`cumd' + A_L`k' - 1.5*AxS_L`k'"
        local cuml "`cuml' + AxS_L`k'"
    }
    quietly lincom `cumn'
    nbs_post h dl_fe_shock `Y' "cum.normal" `k' `=r(estimate)' `=r(se)'
    quietly lincom `cumd'
    nbs_post h dl_fe_shock `Y' "cum.drought_spei_m1.5" `k' `=r(estimate)' `=r(se)'
    quietly lincom `cuml'
    nbs_post h dl_fe_shock `Y' "cum.interaction" `k' `=r(estimate)' `=r(se)'
}
* joint test that mature-canopy interactions are zero (H3)
local jt ""
forvalues k = 3/`K' {
    local jt `jt' AxS_L`k'
}
test `jt'
di as result "H3 joint Wald test (lags 3..`K' interactions = 0): F=" %6.2f r(F) "  p=" %6.4f r(p)

* ---- M3: placebo leads (pre-trend falsification of H1) ----
xtreg `Y' A_F2 A_F1 `Lvars' shock `X' `FE', fe vce(cluster sb)
nbs_post h dl_fe_leads `Y' "F2.agro_cover_share" -2 `=_b[A_F2]' `=_se[A_F2]'
nbs_post h dl_fe_leads `Y' "F1.agro_cover_share" -1 `=_b[A_F1]' `=_se[A_F1]'
forvalues k = 0/`K' {
    nbs_post h dl_fe_leads `Y' "L`k'.agro_cover_share" `k' `=_b[A_L`k']' `=_se[A_L`k']'
}

* ---- M4 & M5: TWFE and Sun & Abraham (2021) event studies (when adoption dates exist) ----
if `has_adopt' > 0 {
    local EV ""
    foreach e of local evlist {
        local EV `EV' ev_`e'
    }
    xtreg `Y' `EV' shock `X' `FE', fe vce(cluster sb)
    foreach e of local evlist {
        local k = cond(substr("`e'", 1, 1) == "m", -real(substr("`e'", 2, .)), real(substr("`e'", 2, .)))
        nbs_post h es_twfe `Y' "event_time" `k' `=_b[ev_`e']' `=_se[ev_`e']'
    }

    levelsof adopt_year if treated_ever, local(cohorts)
    local SA ""
    foreach c of local cohorts {
        foreach e of local evlist {
            quietly count if adopt_year == `c' & ev_`e' == 1
            if r(N) > 0 {
                gen byte sa_`c'_`e' = (adopt_year == `c') & (ev_`e' == 1)
                local SA `SA' sa_`c'_`e'
            }
        }
    }
    xtreg `Y' `SA' shock `X' `FE', fe vce(cluster sb)
    gen byte es_sample = e(sample)
    foreach e of local evlist {
        local k = cond(substr("`e'", 1, 1) == "m", -real(substr("`e'", 2, .)), real(substr("`e'", 2, .)))
        local tot = 0
        foreach c of local cohorts {
            capture confirm variable sa_`c'_`e'
            if !_rc {
                if _se[sa_`c'_`e'] > 0 {
                    quietly count if sa_`c'_`e' == 1 & es_sample
                    local tot = `tot' + r(N)
                }
            }
        }
        if `tot' == 0 continue
        local expr ""
        foreach c of local cohorts {
            capture confirm variable sa_`c'_`e'
            if !_rc {
                if _se[sa_`c'_`e'] > 0 {
                    quietly count if sa_`c'_`e' == 1 & es_sample
                    local w = r(N) / `tot'
                    local expr "`expr' + `w'*sa_`c'_`e'"
                }
            }
        }
        quietly lincom 0 `expr'
        nbs_post h es_iw `Y' "event_time" `k' `=r(estimate)' `=r(se)'
    }
}
else {
    di as text "Skipping M4/M5 event study (no adopt_year cohorts in household panel)"
}
postclose h

* ---- Handoff B: FWL residuals for sub-basin heterogeneity (R Stage 07) ----
quietly xtreg `Y' shock `X' `FE' if !missing(A_mature), fe
predict double ry if e(sample), e
quietly xtreg A_mature shock `X' `FE' if !missing(ry), fe
predict double ra if e(sample), e
keep if !missing(ry, ra)
keep hh_id subbasin_id year ry ra
export delimited using "data/interim/panel_residuals.csv", replace
di as result "Stage 05 OK"
