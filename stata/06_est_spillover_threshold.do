*! Stage 06 - upstream spillovers and canopy tipping threshold on downstream flows (H2)
*  (a) distributed-lag spillover: downstream log flow on strictly-upstream canopy share lags
*  (b) Hansen (2000)-style threshold (hinge) regression on upstream-inclusive canopy share,
*      grid search over tau with LR-inversion 95% CI (critical value 7.35)
*  Unit: gauged sub-basin x year; sub-basin FE + year FE; SEs clustered by sub-basin.
*  Outputs: data/interim/stata_estimates.csv (Handoff B, all Stata models),
*           data/interim/threshold_profile.csv
version 17
clear all
set more off
set varabbrev off
quietly do "data/interim/config.do"
quietly do "stata/_helpers.do"
local K = $max_lag_years

use "data/processed/subbasin_panel.dta", clear
keep if gauged == 1
gen double lq_low  = ln(q_low_obs_mm)
gen double lq_peak = ln(q_peak_obs_mm)
gen double lprecip = ln(precip_mm)
gen double lpet    = ln(pet_mm)
keep if !missing(lq_low, lq_peak, contrib_agro_cover_share)
xtset sb year, yearly

nbs_postfile h "data/interim/_est_thr.dta"
postfile hp str32 outcome_var double(tau rss lr) long n_obs using "data/interim/_thr_profile.dta", replace

* ---- (a) upstream spillover distributed lag (non-headwater sub-basins) ----
local UP ""
forvalues k = 0/`K' {
    local UP `UP' up_L`k'
}
foreach y in lq_low lq_peak {
    areg `y' `UP' lprecip lpet i.year if !missing(up_L`K'), absorb(sb) vce(cluster sb)
    local cum "up_L0"
    forvalues k = 0/`K' {
        nbs_post h spill_dl `y' "L`k'.up_agro_cover_share" `k' `=_b[up_L`k']' `=_se[up_L`k']'
        if `k' > 0 local cum "`cum' + up_L`k'"
        quietly lincom `cum'
        nbs_post h spill_dl `y' "cum.up_agro_cover_share" `k' `=r(estimate)' `=r(se)'
    }
}

* ---- (b) threshold / hinge regression ----
_pctile contrib_agro_cover_share, percentiles(`=100*$thr_trim_low' `=100*$thr_trim_high')
local lo = r(r1)
local hi = r(r2)
local G = $thr_grid_points
foreach y in lq_low lq_peak {
    local best_rss = .
    local best_tau = .
    forvalues g = 0/`=`G'-1' {
        local tau_`g' = `lo' + `g' * (`hi' - `lo') / (`G' - 1)
        capture drop hinge
        gen double hinge = max(0, contrib_agro_cover_share - `tau_`g'')
        quietly areg `y' contrib_agro_cover_share hinge lprecip lpet i.year, absorb(sb)
        local rss_`g' = e(rss)
        local n_`g' = e(N)
        if e(rss) < `best_rss' {
            local best_rss = e(rss)
            local best_tau = `tau_`g''
        }
    }
    local ci_lo = .
    local ci_hi = .
    forvalues g = 0/`=`G'-1' {
        local lr = `n_`g'' * (`rss_`g'' - `best_rss') / `best_rss'
        post hp ("`y'") (`tau_`g'') (`rss_`g'') (`lr') (`n_`g'')
        if `lr' <= 7.35 {
            if missing(`ci_lo') local ci_lo = `tau_`g''
            local ci_hi = `tau_`g''
        }
    }
    capture drop hinge
    gen double hinge = max(0, contrib_agro_cover_share - `best_tau')
    areg `y' contrib_agro_cover_share hinge lprecip lpet i.year, absorb(sb) vce(cluster sb)
    nbs_post h thr_hinge `y' "slope_below_tau" 0 `=_b[contrib_agro_cover_share]' `=_se[contrib_agro_cover_share]'
    nbs_post h thr_hinge `y' "kink_above_tau" 0 `=_b[hinge]' `=_se[hinge]'
    quietly lincom contrib_agro_cover_share + hinge
    nbs_post h thr_hinge `y' "slope_above_tau" 0 `=r(estimate)' `=r(se)'
    post h ("$run_id") ("thr_hinge") ("`y'") ("tau_hat") (0) (`best_tau') (.) (`ci_lo') (`ci_hi') (e(N)) (e(N_clust))
    di as result "`y': tau_hat = " %5.3f `best_tau' "  LR 95% CI [" %5.3f `ci_lo' ", " %5.3f `ci_hi' "]"
}
postclose h
postclose hp

* ---- assemble Handoff B ----
capture confirm file "data/interim/_est_dl.dta"
if _rc == 0 & ("$data_mode" == "synthetic" | "$data_mode" == "real") {
    use "data/interim/_est_dl.dta", clear
    append using "data/interim/_est_thr.dta"
}
else {
    use "data/interim/_est_thr.dta", clear
}
isid model_id outcome_var term_name lag_k
export delimited using "data/interim/stata_estimates.csv", replace
use "data/interim/_thr_profile.dta", clear
export delimited using "data/interim/threshold_profile.csv", replace
di as result "Stage 06 OK"
