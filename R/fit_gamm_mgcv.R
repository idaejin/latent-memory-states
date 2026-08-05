#!/usr/bin/env Rscript
# Proper GAMM via mgcv::bam
# PC_k ~ s(x, bs="tp") + team * season + s(player, bs="re")

suppressPackageStartupMessages({
  library(mgcv)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args) >= 1) args[[1]] else "."
out_dir <- file.path(root, "memory_reps", "outputs")
fig_dir <- file.path(root, "paper", "figures")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

dat <- read.csv(file.path(out_dir, "gamm_mgcv_input.csv"), stringsAsFactors = FALSE)
dat$player <- factor(dat$player)
dat$team <- factor(dat$team)
dat$season <- factor(dat$season)

specs <- list(
  list(name = "PC2_sleep", y = "PC2", x = "sleep", xlab = "Sleep quality", ylab = "PC2"),
  list(name = "PC3_ctl28", y = "PC3", x = "ctl28", xlab = "CTL28", ylab = "PC3"),
  list(name = "PC4_acwr", y = "PC4", x = "acwr", xlab = "ACWR", ylab = "PC4")
)

fit_one <- function(spec) {
  y <- spec$y
  x <- spec$x
  d <- dat[is.finite(dat[[y]]) & is.finite(dat[[x]]), , drop = FALSE]
  fml <- as.formula(sprintf(
    "%s ~ s(%s, k = 8, bs = 'tp') + team * season + s(player, bs = 're')",
    y, x
  ))
  message("Fitting ", spec$name, " n=", nrow(d), " …")
  m <- bam(fml, data = d, method = "fREML", discrete = TRUE)
  sm <- summary(m)

  # Smooth-term row in s.table (exclude player RE)
  st <- sm$s.table
  rn <- rownames(st)
  i_sm <- grep(paste0("^s\\(", x, "\\)"), rn)[1]
  i_pl <- grep("player", rn)[1]

  # Partial effect grid via predict(..., type = "terms")
  xg <- seq(as.numeric(quantile(d[[x]], 0.05)),
            as.numeric(quantile(d[[x]], 0.95)), length.out = 120)
  # modal team×season
  top_reg <- names(sort(table(paste(d$team, d$season, sep = "-")), decreasing = TRUE))[1]
  parts <- strsplit(top_reg, "-", fixed = TRUE)[[1]]
  nd <- data.frame(
    xx = xg,
    team = factor(parts[1], levels = levels(d$team)),
    season = factor(parts[2], levels = levels(d$season)),
    player = d$player[1]
  )
  names(nd)[1] <- x

  pr <- predict(m, newdata = nd, type = "terms", se.fit = TRUE)
  cn <- colnames(pr$fit)
  j <- grep(paste0("^s\\(", x, "\\)"), cn)[1]
  fit <- as.numeric(pr$fit[, j])
  se <- as.numeric(pr$se.fit[, j])
  stopifnot(length(fit) == length(xg), length(se) == length(xg))

  vc <- tryCatch(gam.vcomp(m), error = function(e) NULL)
  re_sd <- if (is.null(vc)) NA_real_ else {
    ii <- grep("player", rownames(vc))[1]
    as.numeric(vc[ii, "std.dev"])
  }

  list(
    model = m,
    n = nrow(d),
    grid_x = xg,
    fit = fit,
    se = se,
    lo = fit - 1.96 * se,
    hi = fit + 1.96 * se,
    edf = as.numeric(st[i_sm, "edf"]),
    ref.df = as.numeric(st[i_sm, "Ref.df"]),
    f_stat = as.numeric(st[i_sm, "F"]),
    p_smooth = as.numeric(st[i_sm, "p-value"]),
    player_edf = as.numeric(st[i_pl, "edf"]),
    r2 = as.numeric(sm$r.sq),
    deviance_expl = as.numeric(sm$dev.expl),
    sigma = sqrt(as.numeric(sm$scale)),
    player_re_sd = re_sd,
    player_re_var = re_sd^2
  )
}

results <- lapply(specs, fit_one)
names(results) <- vapply(specs, `[[`, character(1), "name")

summ <- do.call(rbind, lapply(seq_along(specs), function(i) {
  sp <- specs[[i]]
  r <- results[[i]]
  data.frame(
    model = sp$name,
    response = sp$y,
    smooth = sp$x,
    n = r$n,
    edf = r$edf,
    ref_df = r$ref.df,
    F = r$f_stat,
    p_smooth = r$p_smooth,
    player_edf = r$player_edf,
    r2 = r$r2,
    deviance_explained = r$deviance_expl,
    sigma = r$sigma,
    player_re_sd = r$player_re_sd,
    player_re_var = r$player_re_var,
    stringsAsFactors = FALSE
  )
}))
write.csv(summ, file.path(out_dir, "gamm_mgcv_summary.csv"), row.names = FALSE)
write_json(summ, file.path(out_dir, "gamm_mgcv_summary.json"), pretty = TRUE, dataframe = "rows")
print(summ)

curves_df <- do.call(rbind, lapply(seq_along(specs), function(i) {
  sp <- specs[[i]]
  r <- results[[i]]
  data.frame(
    model = sp$name, x = r$grid_x, fit = r$fit, se = r$se,
    lo = r$fit - 1.96 * r$se, hi = r$fit + 1.96 * r$se
  )
}))
write.csv(curves_df, file.path(out_dir, "gamm_mgcv_curves.csv"), row.names = FALSE)

plot_panels <- function() {
  cols <- c("#0b6e4f", "#1d4e89", "#b45309")
  for (i in seq_along(specs)) {
    sp <- specs[[i]]
    r <- results[[i]]
    d <- dat[is.finite(dat[[sp$y]]) & is.finite(dat[[sp$x]]), , drop = FALSE]
    # Partial residual approx for display: remove team*season + player RE fitted values
    pr_all <- predict(r$model, type = "terms")
    cn <- colnames(pr_all)
    j_sm <- grep(paste0("^s\\(", sp$x, "\\)"), cn)[1]
    # residualized response for scatter = y - (fitted without smooth)
    fv <- fitted(r$model)
    sm_term <- as.numeric(pr_all[, j_sm])
    y_partial <- (d[[sp$y]] - fv) + sm_term + mean(d[[sp$y]], na.rm = TRUE)
    set.seed(1)
    idx <- if (length(y_partial) > 1200) sample.int(length(y_partial), 1200) else seq_along(y_partial)
    plot(d[[sp$x]][idx], y_partial[idx],
         pch = 16, col = adjustcolor("grey40", 0.18), cex = 0.45,
         xlab = sp$xlab, ylab = paste0(sp$ylab, " (partial)"),
         main = sprintf("%s ~ s(%s) + Team×Season + (1|player)", sp$ylab, sp$xlab))
    mu <- mean(d[[sp$y]], na.rm = TRUE)
    polygon(c(r$grid_x, rev(r$grid_x)),
            c(r$lo + mu, rev(r$hi + mu)),
            col = adjustcolor(cols[i], 0.28), border = NA)
    lines(r$grid_x, r$fit + mu, lwd = 2.3, col = cols[i])
    mtext(sprintf("EDF=%.2f; p=%.2g; R²=%.3f (incl. RE); n=%d",
                  r$edf, r$p_smooth, r$r2, r$n),
          side = 3, line = -1.35, cex = 0.7, col = "grey30", adj = 0.02)
  }
}

pdf(file.path(fig_dir, "fig_table_gamm_mgcv.pdf"), width = 10.8, height = 3.6)
par(mfrow = c(1, 3), mar = c(4.2, 4.0, 2.6, 0.8), family = "serif")
plot_panels()
dev.off()

png(file.path(fig_dir, "fig_table_gamm_mgcv.png"), width = 10.8, height = 3.6,
    units = "in", res = 300)
par(mfrow = c(1, 3), mar = c(4.2, 4.0, 2.6, 0.8), family = "serif")
plot_panels()
dev.off()

sink(file.path(out_dir, "gamm_mgcv_models.txt"))
for (nm in names(results)) {
  cat("\n==================== ", nm, " ====================\n")
  print(summary(results[[nm]]$model))
  cat("\nVariance components:\n")
  print(tryCatch(gam.vcomp(results[[nm]]$model), error = function(e) e))
}
sink()

message("Done. Summary: ", file.path(out_dir, "gamm_mgcv_summary.csv"))
message("Figure: ", file.path(fig_dir, "fig_table_gamm_mgcv.pdf"))
