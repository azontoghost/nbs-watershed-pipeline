# Figure 4: Multi-Objective Pareto Trade-off Frontier
cat("Generating Figure 4: Pareto Trade-off Frontier...\n")

if (file.exists("data/processed/portfolio_solutions.csv")) {
  sols <- read.csv("data/processed/portfolio_solutions.csv", stringsAsFactors = FALSE)

  png("outputs/figures/fig4_pareto_portfolio_frontier.png", width = 2400, height = 1200, res = 300)
  par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1), family = "serif")

  # Group strategies cleanly
  sols$label <- ifelse(sols$strategy == "unconstrained", "Unconstrained",
                       paste0("Low-Flow Loss \u2264 ", sols$lowflow_loss_cap_pct, "%"))
  groups <- unique(sols$label)
  cols <- c("#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b")

  plot(sols$cost_musd, sols$peak_reduction_pct, type = "n",
       xlab = "Restoration Portfolio Cost (Million USD)",
       ylab = "Basin Peak Runoff Attenuation (%)",
       main = "A. Flood Attenuation vs Restoration Budget")
  grid(col = "gray85", lty = 1)

  for (i in seq_along(groups)) {
    sub_s <- sols[sols$label == groups[i], ]
    sub_s <- sub_s[order(sub_s$cost_musd), ]
    lines(sub_s$cost_musd, sub_s$peak_reduction_pct, col = cols[i], lwd = 2.2,
          lty = ifelse(groups[i] == "Unconstrained", 2, 1),
          type = "b", pch = 14 + i)
  }
  legend("topleft", bty = "n", cex = 0.85,
         legend = groups, col = cols[seq_along(groups)],
         lwd = 2.2, lty = ifelse(groups == "Unconstrained", 2, 1),
         pch = 14 + seq_along(groups))

  # Panel B: Trade-off between Peak Attenuation and Dry-Season Low-Flow Change
  xr <- range(c(sols$lowflow_change_pct, 0), na.rm = TRUE)
  yr <- range(c(0, sols$peak_reduction_pct), na.rm = TRUE)
  plot(sols$lowflow_change_pct, sols$peak_reduction_pct, type = "n",
       xlim = xr + c(-0.15, 0.25) * diff(xr),
       ylim = yr + c(0, 0.10) * diff(yr),
       xlab = "Basin Dry-Season Low Flow Change (%)",
       ylab = "Basin Peak Runoff Attenuation (%)",
       main = "B. Peak Flood vs Baseflow Depletion Trade-Off")
  grid(col = "gray85", lty = 1)
  abline(v = 0, lty = 2, col = "gray40")

  is_unc <- sols$strategy == "unconstrained"
  points(sols$lowflow_change_pct, sols$peak_reduction_pct,
         col = ifelse(is_unc, "#d62728", ifelse(sols$pareto == 1, "#1f77b4", "#7f7f7f")),
         pch = ifelse(is_unc, 17, ifelse(sols$pareto == 1, 19, 1)),
         cex = 1.1 + sols$cost_musd / max(max(sols$cost_musd), 1))

  text(sols$lowflow_change_pct, sols$peak_reduction_pct,
       labels = paste0("$", round(sols$budget_musd), "M"),
       pos = 4, cex = 0.65, col = "gray30")

  legend("topleft", bty = "n", cex = 0.85,
         legend = c("Low-Flow-Safe Pareto", "Unconstrained (Peak-Only)", "Dominated / Duplicate"),
         col = c("#1f77b4", "#d62728", "#7f7f7f"), pch = c(19, 17, 1))

  dev.off()
  cat("Saved outputs/figures/fig4_pareto_portfolio_frontier.png\n")
}
