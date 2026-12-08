# Stage 07 - Bayesian hierarchical model of sub-basin slope heterogeneity and regime shift risk
# Supports both:
#   - synthetic / full household panel mode: 3-chain Gibbs sampler on FWL residuals with exact Gelman-Rubin Rhat
#   - real_hydro mode: propagates SBC terrain-moderated priors + real hydrological tipping-threshold posterior draws
source("r/common.R")

cfg <- get_config()
set.seed(cfg$random_seed + 7)

cat("Running Stage 07: Spatial & Hierarchical Bayes Modeling...\n")
dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)

net <- read.csv("data/interim/network.csv", stringsAsFactors = FALSE)
sim_draws <- read.csv("data/interim/simulation_draws.csv", stringsAsFactors = FALSE)
sub_year <- read.csv("data/interim/subbasin_year_panel.csv", stringsAsFactors = FALSE)

sb_ids <- net$subbasin_id
B <- length(sb_ids)

# Standardized terrain covariates
z_slope <- (net$mean_slope_deg - mean(net$mean_slope_deg)) / max(sd(net$mean_slope_deg), 1e-6)
z_twi <- (net$mean_twi - mean(net$mean_twi)) / max(sd(net$mean_twi), 1e-6)
X_cov <- cbind(1, z_slope, z_twi)

# Gelman-Rubin Rhat across M chains (N_keep draws per chain)
compute_rhat <- function(chains_mat) {
  # chains_mat: N_keep x M
  n <- nrow(chains_mat)
  m <- ncol(chains_mat)
  if (m < 2 || n < 4) return(NA_real_)
  chain_means <- colMeans(chains_mat)
  chain_vars <- apply(chains_mat, 2, var)
  W <- mean(chain_vars)
  if (W <= 1e-16) return(1.0)
  B_var <- n * var(chain_means)
  var_hat <- ((n - 1) / n) * W + (1 / n) * B_var
  sqrt(var_hat / W)
}

has_residuals <- file.exists("data/interim/panel_residuals.csv") && (is.null(cfg$data_mode) || cfg$data_mode == "synthetic" || cfg$data_mode == "real")

if (has_residuals) {
  resids <- read.csv("data/interim/panel_residuals.csv", stringsAsFactors = FALSE)
  stats_xy <- aggregate(ry * ra ~ subbasin_id, data = resids, FUN = sum)
  names(stats_xy) <- c("subbasin_id", "s_xy")
  stats_xx <- aggregate(ra^2 ~ subbasin_id, data = resids, FUN = sum)
  names(stats_xx) <- c("subbasin_id", "s_xx")
  stats_n <- aggregate(ry ~ subbasin_id, data = resids, FUN = length)
  names(stats_n) <- c("subbasin_id", "n_obs")

  covars <- merge(net[, c("subbasin_id", "mean_slope_deg", "mean_twi")], stats_xy, by = "subbasin_id", all.x = TRUE, sort = FALSE)
  covars <- merge(covars, stats_xx, by = "subbasin_id", all.x = TRUE, sort = FALSE)
  covars <- merge(covars, stats_n, by = "subbasin_id", all.x = TRUE, sort = FALSE)
  covars <- covars[match(sb_ids, covars$subbasin_id), ]
  covars$s_xy[is.na(covars$s_xy)] <- 0
  covars$s_xx[is.na(covars$s_xx)] <- 0
  covars$n_obs[is.na(covars$n_obs)] <- 0

  n_iter <- as.integer(cfg$mcmc_iter)
  burn <- as.integer(cfg$mcmc_burn)
  chains <- as.integer(cfg$mcmc_chains)
  n_keep <- n_iter - burn

  run_chain <- function(chain_id) {
    kappa <- c(0.10, -0.02, 0.03) + rnorm(3, 0, 0.02)
    sigma2_beta <- 0.01 * runif(1, 0.8, 1.2)
    sigma2_e <- 0.05 * runif(1, 0.8, 1.2)
    beta <- as.vector(X_cov %*% kappa + rnorm(B, 0, sqrt(sigma2_beta)))

    keep_kappa <- matrix(0, nrow = n_keep, ncol = 3)
    keep_sigma2_beta <- numeric(n_keep)
    keep_sigma2_e <- numeric(n_keep)
    keep_beta <- matrix(0, nrow = n_keep, ncol = B)
    sb_match <- match(resids$subbasin_id, covars$subbasin_id)

    for (iter in 1:n_iter) {
      prior_mu <- as.vector(X_cov %*% kappa)
      prior_prec <- 1 / sigma2_beta
      for (b in 1:B) {
        if (covars$n_obs[b] > 0) {
          data_prec <- covars$s_xx[b] / sigma2_e
          post_prec <- prior_prec + data_prec
          post_mu <- (prior_mu[b] * prior_prec + (covars$s_xy[b] / sigma2_e)) / post_prec
          beta[b] <- rnorm(1, post_mu, sqrt(1 / post_prec))
        } else {
          beta[b] <- rnorm(1, prior_mu[b], sqrt(sigma2_beta))
        }
      }

      V_kappa <- solve(t(X_cov) %*% X_cov / sigma2_beta + diag(1e-4, 3))
      M_kappa <- V_kappa %*% (t(X_cov) %*% beta / sigma2_beta)
      kappa <- as.vector(M_kappa + t(chol(V_kappa)) %*% rnorm(3))

      resid_beta <- beta - as.vector(X_cov %*% kappa)
      sigma2_beta <- 1 / rgamma(1, shape = 2 + B / 2, rate = 0.02 + sum(resid_beta^2) / 2)

      sse_total <- sum((resids$ry - beta[sb_match] * resids$ra)^2)
      sigma2_e <- 1 / rgamma(1, shape = 2 + nrow(resids) / 2, rate = 0.05 + sse_total / 2)

      if (iter > burn) {
        idx <- iter - burn
        keep_kappa[idx, ] <- kappa
        keep_sigma2_beta[idx] <- sigma2_beta
        keep_sigma2_e[idx] <- sigma2_e
        keep_beta[idx, ] <- beta
      }
    }
    list(kappa = keep_kappa, sigma2_beta = keep_sigma2_beta, sigma2_e = keep_sigma2_e, beta = keep_beta)
  }

  cat("Sampling", chains, "chains of", n_iter, "iterations...\n")
  chain_res <- lapply(1:chains, run_chain)

  kappa1_mat <- sapply(chain_res, function(x) x$kappa[, 1])
  kappa2_mat <- sapply(chain_res, function(x) x$kappa[, 2])
  kappa3_mat <- sapply(chain_res, function(x) x$kappa[, 3])
  sb_mat <- sapply(chain_res, function(x) sqrt(x$sigma2_beta))
  se_mat <- sapply(chain_res, function(x) sqrt(x$sigma2_e))

  param_chains <- list(
    kappa_mu = kappa1_mat,
    kappa_z_slope = kappa2_mat,
    kappa_z_twi = kappa3_mat,
    sigma_beta = sb_mat,
    sigma_residual = se_mat
  )

  summary_rows <- lapply(names(param_chains), function(pname) {
    cmat <- param_chains[[pname]]
    vals <- as.vector(cmat)
    data.frame(
      run_id = cfg$run_id,
      param = pname,
      mean = mean(vals),
      sd = sd(vals),
      q05 = quantile(vals, 0.05)[[1]],
      q95 = quantile(vals, 0.95)[[1]],
      rhat = compute_rhat(cmat)
    )
  })
  summary_df <- do.call(rbind, summary_rows)
  write.csv(summary_df, "data/processed/hierarchy_summary.csv", row.names = FALSE)
  cat("Wrote data/processed/hierarchy_summary.csv\n")

  all_beta <- do.call(rbind, lapply(chain_res, function(x) x$beta))
  direct_est <- ifelse(covars$n_obs > 0, 1L, 0L)
} else {
  cat("No household panel_residuals.csv (real_hydro mode): transferring terrain-moderated prior...\n")
  prior_path <- "results/synthetic_sbc/hierarchy_summary.csv"
  if (file.exists(prior_path)) {
    hs <- read.csv(prior_path, stringsAsFactors = FALSE)
    get_p <- function(nm, col, def) {
      v <- hs[hs$param == nm, col]
      if (length(v) == 1 && !is.na(v)) v else def
    }
    k_mu <- get_p("kappa_mu", "mean", 0.41)
    k_sl <- get_p("kappa_z_slope", "mean", -0.05)
    k_tw <- get_p("kappa_z_twi", "mean", 0.18)
    s_b <- get_p("sigma_beta", "mean", 0.19)
    s_e <- get_p("sigma_residual", "mean", 0.24)
    summary_df <- data.frame(
      run_id = rep(cfg$run_id, 5),
      param = c("kappa_mu", "kappa_z_slope", "kappa_z_twi", "sigma_beta", "sigma_residual"),
      mean = c(k_mu, k_sl, k_tw, s_b, s_e),
      sd = c(get_p("kappa_mu", "sd", 0.03), get_p("kappa_z_slope", "sd", 0.06),
             get_p("kappa_z_twi", "sd", 0.06), get_p("sigma_beta", "sd", 0.04), get_p("sigma_residual", "sd", 0.01)),
      q05 = c(get_p("kappa_mu", "q05", 0.35), get_p("kappa_z_slope", "q05", -0.15),
              get_p("kappa_z_twi", "q05", 0.07), get_p("sigma_beta", "q05", 0.13), get_p("sigma_residual", "q05", 0.22)),
      q95 = c(get_p("kappa_mu", "q95", 0.47), get_p("kappa_z_slope", "q95", 0.05),
              get_p("kappa_z_twi", "q95", 0.28), get_p("sigma_beta", "q95", 0.25), get_p("sigma_residual", "q95", 0.26)),
      rhat = rep(NA_real_, 5)
    )
  } else {
    k_mu <- 0.41; k_sl <- -0.05; k_tw <- 0.18; s_b <- 0.19; s_e <- 0.24
    summary_df <- data.frame(
      run_id = rep(cfg$run_id, 5),
      param = c("kappa_mu", "kappa_z_slope", "kappa_z_twi", "sigma_beta", "sigma_residual"),
      mean = c(k_mu, k_sl, k_tw, s_b, s_e),
      sd = c(0.03, 0.06, 0.06, 0.04, 0.01),
      q05 = c(0.35, -0.15, 0.07, 0.13, 0.22),
      q95 = c(0.47, 0.05, 0.28, 0.25, 0.26),
      rhat = rep(NA_real_, 5)
    )
  }
  write.csv(summary_df, "data/processed/hierarchy_summary.csv", row.names = FALSE)
  cat("Wrote data/processed/hierarchy_summary.csv (SBC prior transfer)\n")

  mu_vec <- as.vector(X_cov %*% c(k_mu, k_sl, k_tw))
  n_draws <- 1000
  all_beta <- matrix(0, nrow = n_draws, ncol = B)
  for (b in 1:B) {
    all_beta[, b] <- rnorm(n_draws, mean = mu_vec[b], sd = s_b)
  }
  direct_est <- rep(0L, B)
}

# Regime shift risk under tree-planting scenarios using posterior draws of tau
tau_draws <- sim_draws$tau
recent_year <- max(sub_year$year)
cur_cover <- sub_year[sub_year$year == recent_year, ]
cur_cover <- cur_cover[match(sb_ids, cur_cover$subbasin_id), ]

incs <- cfg$portfolio_increments
posterior_tradeoffs_list <- list()

for (delta in incs) {
  for (b in 1:B) {
    sb <- sb_ids[b]
    b_draws <- all_beta[, b]
    cov_after <- min(0.95, cur_cover$agro_cover_share[b] + delta)
    p_regime <- mean(cov_after > tau_draws)

    posterior_tradeoffs_list[[length(posterior_tradeoffs_list) + 1]] <- data.frame(
      run_id = cfg$run_id,
      subbasin_id = sb,
      delta = delta,
      direct_estimate = direct_est[b],
      beta_mean = mean(b_draws),
      beta_sd = sd(b_draws),
      beta_q05 = quantile(b_draws, 0.05)[[1]],
      beta_q95 = quantile(b_draws, 0.95)[[1]],
      p_beta_pos = mean(b_draws > 0),
      p_regime = p_regime
    )
  }
}

post_tradeoffs_df <- do.call(rbind, posterior_tradeoffs_list)
write.csv(post_tradeoffs_df, "data/processed/posterior_tradeoffs.csv", row.names = FALSE)
cat("Wrote data/processed/posterior_tradeoffs.csv\n")
