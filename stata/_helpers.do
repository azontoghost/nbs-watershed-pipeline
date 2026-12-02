*! Shared Stata helpers for the NbS pipeline (loaded by every do-file)
version 17

* nbs_post handle model_id outcome term_label lag_k estimate se
*   posts one estimate row using the active e() (e(N), e(N_clust)); 95% CI uses t(G-1)
capture program drop nbs_post
program define nbs_post
    args h model outcome term lag b se
    local G = e(N_clust)
    local crit = invttail(`G' - 1, 0.025)
    post `h' ("$run_id") ("`model'") ("`outcome'") ("`term'") (`lag') (`b') (`se') ///
        (`b' - `crit' * `se') (`b' + `crit' * `se') (e(N)) (`G')
end

* nbs_postfile handle path : opens a postfile with the stata_estimates contract schema
capture program drop nbs_postfile
program define nbs_postfile
    args h path
    postfile `h' str40 run_id str32 model_id str32 outcome_var str48 term_name int lag_k ///
        double(estimate std_error ci_low ci_high) long(n_obs n_clusters) using "`path'", replace
end
