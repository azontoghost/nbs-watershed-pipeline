# Stage 08 - Publication-grade figures and diagnostic plots in base R
# Handles both synthetic (full household panel + ground truth) and real_hydro (gauged basin) modes.
source("r/common.R")

cfg <- get_config()
cat("Running Stage 08: Generating Publication Figures...\n")

dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)

stata_est <- read.csv("data/interim/stata_estimates.csv", stringsAsFactors = FALSE)
has_dl_fe <- any(stata_est$model_id == "dl_fe")
has_gt <- file.exists("data/raw/ground_truth.csv")

# ----------------- Figure 1: Maturation Dynamics OR Real-Basin Calibration & Spillovers -----------------
png("outputs/figures/fig1_maturation_dynamics.png", width = 2400, height = 1200, res = 300)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1), family = "serif")

if (has_dl_fe) {
  dl_fe <- stata_est[stata_est$model_id == "dl_fe" & startsWith(stata_est$term_name, "L"), ]
  dl_fe <- dl_fe[order(dl_fe$lag_k), ]
  dl_cum <- stata_est[stata_est$model_id == "dl_fe" & stata_est$term_name == "cum.agro_cover_share", ]
  dl_cum <- dl_cum[order(dl_cum$lag_k), ]

  dl_shock <- stata_est[stata_est$model_id == "dl_fe_shock", ]
  cum_norm <- dl_shock[dl_shock$term_name == "cum.normal", ]
  cum_norm <- cum_norm[order(cum_norm$lag_k), ]
  cum_drgt <- dl_shock[dl_shock$term_name == "cum.drought_spei_m1.5", ]
  cum_drgt <- cum_drgt[order(cum_drgt$lag_k), ]

  plot(dl_cum$lag_k, dl_cum$estimate, type = "n",
       ylim = range(c(dl_cum$ci_low, dl_cum$ci_high, dl_fe$ci_low, dl_fe$ci_high, -0.02), na.rm = TRUE),
       xlab = "Maturation Lag Horizon k (Years Post-Planting)",
       ylab = "Marginal Effect on Log Crop Yield",
       main = "A. Delayed Agroforestry Maturation (H1)")
  grid(col = "gray85", lty = 1)
  abline(h = 0, lty = 2, col = "gray40")
  polygon(c(dl_cum$lag_k, rev(dl_cum$lag_k)),
          c(dl_cum$ci_low, rev(dl_cum$ci_high)),
          col = rgb(0.12, 0.47, 0.71, 0.2), border = NA)
  lines(dl_cum$lag_k, dl_cum$estimate, col = "#1f77b4", lwd = 2.5, type = "b", pch = 19)
  lines(dl_fe$lag_k, dl_fe$estimate, col = "#ff7f0e", lwd = 2, lty = 2, type = "b", pch = 17)
  legend("topleft", bty = "n",
         legend = c("Cumulative Effect (\u2211 \u03b2)", "Pointwise Lag (\u03b2_k)", "95% CI"),
         col = c("#1f77b4", "#ff7f0e", rgb(0.12, 0.47, 0.71, 0.3)),
         lwd = c(2.5, 2, 8), lty = c(1, 2, 1), pch = c(19, 17, NA))

  plot(cum_norm$lag_k, cum_norm$estimate, type = "n",
       ylim = range(c(cum_norm$ci_low, cum_norm$ci_high, cum_drgt$ci_low, cum_drgt$ci_high, -0.02), na.rm = TRUE),
       xlab = "Maturation Lag Horizon k (Years Post-Planting)",
       ylab = "Cumulative Marginal Effect on Yield",
       main = "B. Drought Insurance Interaction (H3)")
  grid(col = "gray85", lty = 1)
  abline(h = 0, lty = 2, col = "gray40")
  polygon(c(cum_drgt$lag_k, rev(cum_drgt$lag_k)),
          c(cum_drgt$ci_low, rev(cum_drgt$ci_high)),
          col = rgb(0.84, 0.15, 0.16, 0.2), border = NA)
  lines(cum_drgt$lag_k, cum_drgt$estimate, col = "#d62728", lwd = 2.5, type = "b", pch = 15)
  polygon(c(cum_norm$lag_k, rev(cum_norm$lag_k)),
          c(cum_norm$ci_low, rev(cum_norm$ci_high)),
          col = rgb(0.12, 0.47, 0.71, 0.2), border = NA)
  lines(cum_norm$lag_k, cum_norm$estimate, col = "#1f77b4", lwd = 2.5, type = "b", pch = 19)
  legend("topleft", bty = "n",
         legend = c("Drought Shock (SPEI = -1.5)", "Normal Climate (SPEI = 0)", "95% CI"),
         col = c("#d62728", "#1f77b4", "gray60"),
         lwd = c(2.5, 2.5, 8), lty = c(1, 1, 1), pch = c(15, 19, NA))
} else {
  # Real-basin mode: Panel A = Simulated vs Observed Runoff (GloFAS), Panel B = Upstream Spillover DL
  sub_p <- read.csv("data/interim/subbasin_year_panel.csv", stringsAsFactors = FALSE)
  g <- sub_p[!is.na(sub_p$q_low_obs_mm) & !is.na(sub_p$q_peak_obs_mm) & sub_p$q_low_obs_mm > 0, ]
  lim_rng <- range(c(g$q_low_obs_mm, g$q_low_mm, g$q_peak_obs_mm, g$q_peak_mm), na.rm = TRUE)
  plot(g$q_low_obs_mm, g$q_low_mm, log = "xy", xlim = lim_rng, ylim = lim_rng,
       pch = 19, col = rgb(0.12, 0.47, 0.71, 0.45), cex = 0.8,
       xlab = "Observed GloFAS Runoff (mm/month, log scale)",
       ylab = "Calibrated Simulator Runoff (mm/month, log scale)",
       main = "A. Hydrological Calibration Fit (Real Catchment)")
  grid(col = "gray85", lty = 1)
  points(g$q_peak_obs_mm, g$q_peak_mm, pch = 17, col = rgb(0.84, 0.15, 0.16, 0.45), cex = 0.8)
  abline(0, 1, lty = 2, col = "black", lwd = 1.5)
  r2_lo <- round(cor(log(g$q_low_obs_mm), log(g$q_low_mm))^2, 2)
  r2_pk <- round(cor(log(g$q_peak_obs_mm), log(g$q_peak_mm))^2, 2)
  legend("topleft", bty = "n",
         legend = c(paste0("Dry-Season Low Flow (log R\u00b2 = ", r2_lo, ")"),
                    paste0("Wet-Season Peak Flow (log R\u00b2 = ", r2_pk, ")"),
                    "1:1 Line"),
         col = c("#1f77b4", "#d62728", "black"), pch = c(19, 17, NA), lty = c(NA, NA, 2), lwd = c(NA, NA, 1.5))

  sp_lo <- stata_est[stata_est$model_id == "spill_dl" & stata_est$outcome_var == "lq_low" & stata_est$term_name == "cum.up_agro_cover_share", ]
  sp_pk <- stata_est[stata_est$model_id == "spill_dl" & stata_est$outcome_var == "lq_peak" & stata_est$term_name == "cum.up_agro_cover_share", ]
  sp_lo <- sp_lo[order(sp_lo$lag_k), ]
  sp_pk <- sp_pk[order(sp_pk$lag_k), ]
  yrng <- range(c(sp_lo$ci_low, sp_lo$ci_high, sp_pk$ci_low, sp_pk$ci_high, -0.5, 0.5), na.rm = TRUE)
  plot(sp_lo$lag_k, sp_lo$estimate, type = "n", ylim = yrng,
       xlab = "Upstream Canopy Lag Horizon k (Years)",
       ylab = "Cumulative Downstream Log-Flow Elasticity",
       main = "B. Upstream Spillover Dynamics (Stata DL)")
  grid(col = "gray85", lty = 1)
  abline(h = 0, lty = 2, col = "gray40")
  polygon(c(sp_lo$lag_k, rev(sp_lo$lag_k)), c(sp_lo$ci_low, rev(sp_lo$ci_high)),
          col = rgb(0.12, 0.47, 0.71, 0.18), border = NA)
  lines(sp_lo$lag_k, sp_lo$estimate, col = "#1f77b4", lwd = 2.5, type = "b", pch = 19)
  polygon(c(sp_pk$lag_k, rev(sp_pk$lag_k)), c(sp_pk$ci_low, rev(sp_pk$ci_high)),
          col = rgb(0.84, 0.15, 0.16, 0.18), border = NA)
  lines(sp_pk$lag_k, sp_pk$estimate, col = "#d62728", lwd = 2.5, type = "b", pch = 17)
  legend("topleft", bty = "n",
         legend = c("Dry-Season Low Flow", "Wet-Season Peak Flow", "95% CI"),
         col = c("#1f77b4", "#d62728", "gray60"), lwd = c(2.5, 2.5, 8), pch = c(19, 17, NA))
}

dev.off()
cat("Saved outputs/figures/fig1_maturation_dynamics.png\n")

# ----------------- Figure 2: Non-Linear Tipping Points (H2) -----------------
thr_prof <- read.csv("data/interim/threshold_profile.csv", stringsAsFactors = FALSE)
prof_low <- thr_prof[thr_prof$outcome_var == "lq_low", ]
prof_low <- prof_low[order(prof_low$tau), ]

calib_prof <- read.csv("data/interim/calibration_profile.csv", stringsAsFactors = FALSE)
tau_agg <- aggregate(posterior_weight ~ tau, data = calib_prof, FUN = sum)
tau_agg <- tau_agg[order(tau_agg$tau), ]
tau_map <- tau_agg$tau[which.max(tau_agg$posterior_weight)]

png("outputs/figures/fig2_threshold_regime_shift.png", width = 2400, height = 1200, res = 300)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1), family = "serif")

lr_ymax <- max(c(prof_low$lr, 10), na.rm = TRUE)
plot(prof_low$tau, prof_low$lr, type = "l", lwd = 2.5, col = "#2ca02c",
     ylim = c(0, lr_ymax * 1.05),
     xlab = "Threshold Canopy Density \u03c4",
     ylab = "Hansen LR Statistic for Low-Flow Deficit",
     main = "A. Empirical Identification of \u03c4 (H2)")
grid(col = "gray85", lty = 1)
abline(h = 7.35, col = "#d62728", lty = 2, lwd = 1.5)
text(mean(prof_low$tau), min(lr_ymax * 0.95, 7.35 + lr_ymax * 0.06),
     "95% Critical Value (LR = 7.35)", col = "#d62728", cex = 0.85)

tau_est <- stata_est[stata_est$model_id == "thr_hinge" & stata_est$outcome_var == "lq_low" & stata_est$term_name == "tau_hat", ]
abline(v = tau_est$estimate, col = "#1f77b4", lwd = 2)
legend("topright", bty = "n",
       legend = c("LR Profile", paste0("Stata Estimate (\u03c4 = ", round(tau_est$estimate, 3), ")")),
       col = c("#2ca02c", "#1f77b4"), lwd = c(2.5, 2), lty = c(1, 1))

plot(tau_agg$tau, tau_agg$posterior_weight, type = "h", lwd = 4, col = "#1f77b4",
     xlab = "Canopy Tipping Threshold \u03c4",
     ylab = "Hydrological Posterior Density",
     main = "B. Hydrological Calibration Posterior")
grid(col = "gray85", lty = 1)
if (has_gt) {
  gt <- read.csv("data/raw/ground_truth.csv", stringsAsFactors = FALSE)
  true_tau <- gt$value[gt$param == "tau"][1]
  abline(v = true_tau, col = "black", lty = 3, lwd = 2)
  legend("topleft", bty = "n",
         legend = c(paste0("Calibration Posterior (MAP = ", round(tau_map, 3), ")"),
                    paste0("True Simulated \u03c4 (", round(true_tau, 3), ")")),
         col = c("#1f77b4", "black"), lwd = c(4, 2), lty = c(1, 3))
} else {
  abline(v = tau_est$estimate, col = "#2ca02c", lty = 2, lwd = 2)
  legend("topleft", bty = "n",
         legend = c(paste0("Hydrological Posterior (MAP = ", round(tau_map, 3), ")"),
                    paste0("Econometric \u03c4 (", round(tau_est$estimate, 3), ")")),
         col = c("#1f77b4", "#2ca02c"), lwd = c(4, 2), lty = c(1, 2))
}

dev.off()
cat("Saved outputs/figures/fig2_threshold_regime_shift.png\n")

# ----------------- Figure 3: Spatial Hierarchy & Terrain Heterogeneity -----------------
post_tr <- read.csv("data/processed/posterior_tradeoffs.csv", stringsAsFactors = FALSE)
net <- read.csv("data/interim/network.csv", stringsAsFactors = FALSE)

incs <- sort(unique(post_tr$delta))
tr_low <- merge(post_tr[abs(post_tr$delta - incs[1]) < 1e-6, ], net, by = "subbasin_id")
tr_hi <- merge(post_tr[abs(post_tr$delta - tail(incs, 1)) < 1e-6, ], net, by = "subbasin_id")

png("outputs/figures/fig3_spatial_heterogeneity.png", width = 2400, height = 1200, res = 300)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1), family = "serif")

plot(tr_low$mean_twi, tr_low$beta_mean, pch = 19,
     col = rgb(0.12, 0.47, 0.71, 0.7), cex = 1.2,
     xlab = "Topographic Wetness Index (TWI)",
     ylab = "Sub-basin Resilience Slope \u03b2_b",
     main = "A. Terrain Moderation of Resilience")
grid(col = "gray85", lty = 1)
if (sd(tr_low$mean_twi) > 0 && sd(tr_low$beta_mean) > 0) {
  abline(lm(beta_mean ~ mean_twi, data = tr_low), col = "#d62728", lwd = 2)
}

plot(tr_low$mean_slope_deg, tr_low$p_regime, pch = 19,
     ylim = c(0, 1.05),
     col = rgb(0.12, 0.47, 0.71, 0.65), cex = 1.1,
     xlab = "Mean Terrain Slope (degrees)",
     ylab = "Regime Shift Exceedance Probability P(A + \u0394A > \u03c4)",
     main = "B. Vulnerability to Low-Flow Collapse")
grid(col = "gray85", lty = 1)
points(tr_hi$mean_slope_deg, tr_hi$p_regime, pch = 17, col = rgb(0.84, 0.15, 0.16, 0.65), cex = 1.1)
abline(h = 0.5, lty = 2, col = "gray40")
legend("topleft", bty = "n",
       legend = c(paste0("+\u0394A = ", incs[1]), paste0("+\u0394A = ", tail(incs, 1)), "Safety Cap (P = 0.5)"),
       col = c("#1f77b4", "#d62728", "gray40"), pch = c(19, 17, NA), lty = c(NA, NA, 2))

dev.off()
cat("Saved outputs/figures/fig3_spatial_heterogeneity.png\n")
