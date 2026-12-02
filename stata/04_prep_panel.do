*! Stage 04 - merge Python Handoff A with the household panel; lags, leads, shocks, event time
*  Inputs : data/interim/subbasin_year_panel.csv, data/interim/cluster_year_panel.csv,
*           data/raw/household_panel.csv (LSMS-ISA style; synthetic in data_mode=synthetic)
*  Outputs: data/processed/subbasin_panel.dta, data/processed/analysis_panel.dta
version 17
clear all
set more off
set varabbrev off
quietly do "data/interim/config.do"
quietly do "stata/_helpers.do"
local K = $max_lag_years

* ---------------- sub-basin x year panel (Handoff A) ----------------
import delimited using "data/interim/subbasin_year_panel.csv", clear varnames(1) case(preserve) encoding("utf-8") stringcols(1 2 3 4)
capture confirm string variable subbasin_id
if _rc {
    di as error "contract violation: subbasin_id must be a string key"
    exit 459
}
assert run_id == "$run_id"
isid subbasin_id year
encode subbasin_id, gen(sb)
encode region_id, gen(region)
xtset sb year, yearly
forvalues k = 0/`K' {
    gen double A_L`k' = L`k'.agro_cover_share
    gen double up_L`k' = L`k'.up_agro_cover_share
}
forvalues k = 1/2 {
    gen double A_F`k' = F`k'.agro_cover_share
}
local mat ""
forvalues k = 3/`K' {
    local mat `mat' A_L`k'
}
egen double A_mature = rowmean(`mat')
replace A_mature = . if missing(A_L`K')
label var A_mature "Mature canopy index: mean agro cover share at lags 3..`K'"
compress
save "data/processed/subbasin_panel.dta", replace

capture confirm file "data/raw/household_panel.csv"
if _rc != 0 {
    di as result "Stage 04 OK (real_hydro mode: subbasin_panel.dta saved, no household_panel.csv)"
    exit 0
}

keep subbasin_id year sb region A_L* A_F* A_mature agro_cover_share $climate_shock_metric adopt_year
rename $climate_shock_metric shock
tempfile sbp
save `sbp'

* ---------------- cluster x year panel (Handoff A) ----------------
import delimited using "data/interim/cluster_year_panel.csv", clear varnames(1) case(preserve) encoding("utf-8") stringcols(1 2 3)
isid cluster_id year
keep cluster_id subbasin_id year buffer_agro_share buffer_slope_deg buffer_twi buffer_soc_gkg buffer_clay_pct
tempfile clp
save `clp'

* ---------------- household panel ----------------
import delimited using "data/raw/household_panel.csv", clear varnames(1) case(preserve) encoding("utf-8") stringcols(1 2)
isid hh_id year
merge m:1 cluster_id year using `clp', keep(match master)
assert _merge == 3
drop _merge
merge m:1 subbasin_id year using `sbp', keep(match master)
assert _merge == 3
drop _merge

encode hh_id, gen(hh)
xtset hh year
gen double log_farm_size = ln(farm_size_ha)
gen double fert_100kg = fert_kg_ha / 100
gen int rel_time = year - adopt_year
gen byte treated_ever = !missing(adopt_year)
quietly count if treated_ever == 1
local has_adopt = r(N)

* binned event-time dummies (-4 bins <=-4, +6 bins >=6; -1 omitted reference)
local evlist ""
if `has_adopt' > 0 {
    forvalues e = -4/6 {
        if `e' == -1 continue
        local nm = cond(`e' < 0, "m" + string(abs(`e')), "p" + string(`e'))
        gen byte ev_`nm' = 0
        if `e' == -4 {
            replace ev_`nm' = 1 if treated_ever & rel_time <= -4
        }
        else if `e' == 6 {
            replace ev_`nm' = 1 if treated_ever & rel_time >= 6
        }
        else {
            replace ev_`nm' = 1 if treated_ever & rel_time == `e'
        }
        local evlist `evlist' `nm'
    }
}
char _dta[evlist] "`evlist'"
char _dta[has_adopt] "`has_adopt'"
char _dta[run_id] "$run_id"
label data "Household x year analysis panel ($run_id)"
compress
save "data/processed/analysis_panel.dta", replace
di as result "Stage 04 OK: " _N " household-years"
