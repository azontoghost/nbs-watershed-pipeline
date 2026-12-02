import pandas as pd
import numpy as np

gt = pd.read_csv('data/raw/ground_truth.csv')
est = pd.read_csv('data/interim/stata_estimates.csv')
hsum = pd.read_csv('data/processed/hierarchy_summary.csv')

print('=== 1. TIPPING THRESHOLD RECOVERY (TAU) ===')
true_tau = gt[gt.param=='tau']['value'].values[0]
calib_prof = pd.read_csv('data/interim/calibration_profile.csv')
calib_tau = calib_prof.groupby('tau')['posterior_weight'].sum().idxmax()
stata_tau = est[(est.model_id=='thr_hinge') & (est.outcome_var=='lq_low') & (est.term_name=='tau_hat')]
est_val = stata_tau['estimate'].values[0]
ci_l = stata_tau['ci_low'].values[0]
ci_h = stata_tau['ci_high'].values[0]
print(f'True Tau: {true_tau:.3f} | Python Calib Tau: {calib_tau:.3f} | Stata Threshold Tau: {est_val:.3f} [95% CI: {ci_l:.3f}, {ci_h:.3f}]')

print('\n=== 2. MATURATION LAGS RECOVERY (BETA_K) ===')
dl = est[(est.model_id=='dl_fe') & (est.term_name.str.startswith('L'))].sort_values('lag_k')
gt_beta = gt[gt.param=='beta'].sort_values('k')
comp_beta = pd.DataFrame({
    'k': dl['lag_k'].values,
    'True': np.round(gt_beta['value'].values, 4),
    'Estimate': np.round(dl['estimate'].values, 4),
    'SE': np.round(dl['std_error'].values, 4),
    'CI_low': np.round(dl['ci_low'].values, 4),
    'CI_high': np.round(dl['ci_high'].values, 4)
})
print(comp_beta.to_string(index=False))

print('\n=== 3. DROUGHT INTERACTION RECOVERY (LAMBDA_K) ===')
dl_s = est[(est.model_id=='dl_fe_shock') & (est.term_name.str.contains('#shock'))].sort_values('lag_k')
gt_lam = gt[gt.param=='lambda'].sort_values('k')
comp_lam = pd.DataFrame({
    'k': dl_s['lag_k'].values,
    'True': np.round(gt_lam['value'].values, 4),
    'Estimate': np.round(dl_s['estimate'].values, 4),
    'SE': np.round(dl_s['std_error'].values, 4),
    'CI_low': np.round(dl_s['ci_low'].values, 4),
    'CI_high': np.round(dl_s['ci_high'].values, 4)
})
print(comp_lam.to_string(index=False))

print('\n=== 4. SPATIAL HIERARCHY RECOVERY (KAPPA) ===')
for p in ['kappa_mu', 'kappa_z_slope', 'kappa_z_twi']:
    t_val = gt[gt.param==p]['value'].values[0]
    e_val = hsum[hsum.param==p]['mean'].values[0]
    e_sd = hsum[hsum.param==p]['sd'].values[0]
    print(f'{p:15s}: True={t_val:+.4f} | Posterior Mean={e_val:+.4f} (SD={e_sd:.4f})')
