## Updated on 1/22/2026

## Simulated Data:
set.seed(2026)
f <- function(x) dnorm(x, mean = -0.4, sd = 0.05)
#xgrid <- seq(-1.8, 1.8, length.out = 2500)
xgrid <- rnorm(2500, 0,1)
sigma <- 0.3   # control noise level

# add normal noise to f
ygrid <- f(xgrid) + rnorm(length(xgrid), mean = 0, sd = sigma)

dat <- data.frame(x = xgrid, y = ygrid)


plot(dat$x, dat$y,
     pch = 16, cex = 0.5, col = "black",
     main = sprintf("Noise level sigma = %.1f", sigma),
     xlab = "x", ylab = "y")
grid()
peak_x <- -0.4
peak_y <- f(peak_x)
points(peak_x, peak_y, col = "red", pch = 19, cex = 1.2)
text(peak_x, peak_y, labels = paste0("Peak at x=", peak_x), pos = 3, col = "red")

df <- dat
X <- as.matrix(df$x)
X
dat


# ============================================================
# Split–Merge strata construction driven by GEOMETRIC MEAN:
#   D(S) = sqrt( sigma_x(S) * sigma_y(S) )
#
# sigma_x(S): Sqrl2 proxy (high-d friendly)
#   sigma_x = sqrt( mean_k Var(X^(k)) )
#
# sigma_y(S): within-stratum sd
#   sigma_y = sqrt( Var(y) )
#
# Strata are contiguous in Y (initially via quantile bins).
# Merge adjacent strata if joint dispersion doesn't increase much.
# Split a stratum if joint dispersion decreases enough after splitting.
# ============================================================

split_merge_strata_gm <- function(
    df,
    feature_cols = NULL,
    y_col = "y",
    K_init = 20,
    min_size = 50,
    merge_tol = 0.02,        # allow <=2% relative increase in joint dispersion when merging
    split_gain = 0.05,       # require >=5% relative decrease in joint dispersion when splitting
    split_candidates = 9,    # number of internal candidate cuts to try
    max_iter = 200,
    verbose = TRUE
) {
  stopifnot(y_col %in% names(df))
  if (is.null(feature_cols)) feature_cols <- setdiff(names(df), y_col)
  if (length(feature_cols) == 0) stop("No feature_cols provided.")
  
  y <- df[[y_col]]
  if (!is.numeric(y)) stop("y_col must be numeric for regression strata.")
  
  # ----- sigma_x: Sqrl2 dispersion on X: sqrt(mean(var per feature)) -----
  sigma_sqrl2_x <- function(X) {
    n <- nrow(X)
    if (is.null(n) || n <= 1) return(0)
    v <- apply(X, 2, stats::var)
    v[!is.finite(v)] <- 0
    sqrt(mean(v))
  }
  
  # ----- sigma_y: within-stratum sd on y -----
  sigma_y_sd <- function(idx) {
    if (length(idx) <= 1) return(0)
    sy <- sqrt(stats::var(y[idx], na.rm = TRUE))
    if (!is.finite(sy)) sy <- 0
    sy
  }
  
  # ----- joint dispersion D(S) = sqrt(sx * sy) -----
  joint_dispersion <- function(idx) {
    Xk <- as.matrix(df[idx, feature_cols, drop = FALSE])
    sx <- sigma_sqrl2_x(Xk)
    sy <- sigma_y_sd(idx)
    dj <- sqrt(sx * sy)
    if (!is.finite(dj)) dj <- 0
    dj
  }
  
  # ----- Build initial Y-quantile bins (contiguous in Y) -----
  probs <- seq(0, 1, length.out = K_init + 1)
  brks <- unique(stats::quantile(y, probs = probs, na.rm = TRUE, names = FALSE))
  if (length(brks) < 2) stop("Not enough unique Y values to create bins.")
  
  strata <- cut(y, breaks = brks, include.lowest = TRUE, right = TRUE)
  strata_id <- as.integer(strata)
  strata_id <- as.integer(factor(strata_id))  # compact ids to 1..K
  
  # ----- Utility: summary for current strata (stores sx, sy, dj) -----
  strata_summary <- function(strata_id) {
    K <- max(strata_id)
    out <- data.frame(
      stratum = 1:K,
      n = integer(K),
      y_min = numeric(K),
      y_max = numeric(K),
      sigma_x = numeric(K),
      sigma_y = numeric(K),
      disp_joint = numeric(K),
      stringsAsFactors = FALSE
    )
    for (k in 1:K) {
      idx <- which(strata_id == k)
      out$n[k] <- length(idx)
      out$y_min[k] <- min(y[idx], na.rm = TRUE)
      out$y_max[k] <- max(y[idx], na.rm = TRUE)
      
      Xk <- as.matrix(df[idx, feature_cols, drop = FALSE])
      sx <- sigma_sqrl2_x(Xk)
      sy <- sigma_y_sd(idx)
      dj <- sqrt(sx * sy)
      
      out$sigma_x[k] <- sx
      out$sigma_y[k] <- sy
      out$disp_joint[k] <- if (is.finite(dj)) dj else 0
    }
    out
  }
  
  # ----- Candidate split points inside a stratum (by Y quantiles within stratum) -----
  candidate_cuts_within <- function(idx) {
    yy <- y[idx]
    if (length(yy) < 2 * min_size) return(numeric(0))
    qs <- seq(0, 1, length.out = split_candidates + 2)
    qs <- qs[-c(1, length(qs))]  # remove endpoints
    cuts <- unique(stats::quantile(yy, probs = qs, na.rm = TRUE, names = FALSE))
    cuts
  }
  
  # ----- MERGE evaluation between adjacent strata k and k+1 -----
  # merge if joint dispersion increases by at most merge_tol relative to baseline.
  merge_cost <- function(k, strata_id, summ) {
    idx1 <- which(strata_id == k)
    idx2 <- which(strata_id == (k + 1))
    if (length(idx1) == 0 || length(idx2) == 0) return(list(ok = FALSE))
    if ((length(idx1) + length(idx2)) < min_size) return(list(ok = FALSE))
    
    dj_merged <- joint_dispersion(c(idx1, idx2))
    
    # baseline: weighted average of current joint dispersions
    base <- (summ$disp_joint[k] * summ$n[k] + summ$disp_joint[k + 1] * summ$n[k + 1]) /
      (summ$n[k] + summ$n[k + 1] + 1e-12)
    
    rel_increase <- if (base > 0) (dj_merged - base) / base else 0
    
    list(
      ok = is.finite(rel_increase) && rel_increase <= merge_tol,
      rel_increase = rel_increase,
      dj_merged = dj_merged
    )
  }
  
  # ----- SPLIT evaluation for stratum k -----
  # split if weighted child joint dispersion decreases by at least split_gain.
  best_split <- function(k, strata_id, summ) {
    idx <- which(strata_id == k)
    n_k <- length(idx)
    if (n_k < 2 * min_size) return(list(ok = FALSE))
    
    cuts <- candidate_cuts_within(idx)
    if (length(cuts) == 0) return(list(ok = FALSE))
    
    dj_parent <- summ$disp_joint[k]
    best <- list(ok = FALSE, gain = -Inf)
    
    for (c0 in cuts) {
      left <- idx[y[idx] <= c0]
      right <- idx[y[idx] >  c0]
      if (length(left) < min_size || length(right) < min_size) next
      
      dj_l <- joint_dispersion(left)
      dj_r <- joint_dispersion(right)
      
      # weighted joint dispersion after split
      dj_child <- (dj_l * length(left) + dj_r * length(right)) / (n_k + 1e-12)
      
      # relative decrease (gain)
      gain <- if (dj_parent > 0) (dj_parent - dj_child) / dj_parent else 0
      
      if (is.finite(gain) && gain > best$gain) {
        best <- list(
          ok = TRUE, cut = c0, gain = gain,
          dj_l = dj_l, dj_r = dj_r,
          n_l = length(left), n_r = length(right)
        )
      }
    }
    
    if (!isTRUE(best$ok)) return(list(ok = FALSE))
    best$ok <- best$gain >= split_gain
    best
  }
  
  # ----- Apply merge: merge k and k+1 -----
  apply_merge <- function(k, strata_id) {
    strata_id[strata_id == (k + 1)] <- k
    strata_id[strata_id > (k + 1)] <- strata_id[strata_id > (k + 1)] - 1
    as.integer(strata_id)
  }
  
  # ----- Apply split: split k into k and new (k+1) based on cut -----
  apply_split <- function(k, cut, strata_id) {
    idx <- which(strata_id == k)
    right <- idx[y[idx] > cut]
    strata_id[strata_id > k] <- strata_id[strata_id > k] + 1
    strata_id[right] <- k + 1
    as.integer(strata_id)
  }
  
  # ============================================================
  # Main loop: greedily merge or split until no change
  # Strategy: do best merge if any; otherwise do best split if any.
  # ============================================================
  iter <- 0
  repeat {
    iter <- iter + 1
    if (iter > max_iter) {
      if (verbose) message("Reached max_iter; stopping.")
      break
    }
    
    summ <- strata_summary(strata_id)
    K <- nrow(summ)
    changed <- FALSE
    
    # ---- 1) Try MERGE: best (smallest rel_increase) feasible merge ----
    if (K >= 2) {
      merge_stats <- lapply(1:(K - 1), function(k) {
        mc <- merge_cost(k, strata_id, summ)
        if (!isTRUE(mc$ok)) return(NULL)
        c(k = k, rel_increase = mc$rel_increase)
      })
      merge_stats <- merge_stats[!vapply(merge_stats, is.null, logical(1))]
      
      if (length(merge_stats) > 0) {
        M <- do.call(rbind, merge_stats)
        k_best <- M[which.min(M[, "rel_increase"]), "k"]
        if (verbose) message(sprintf(
          "Iter %d: MERGE strata %d & %d (rel_increase=%.4f)",
          iter, k_best, k_best + 1, min(M[, "rel_increase"])
        ))
        strata_id <- apply_merge(k_best, strata_id)
        changed <- TRUE
      }
    }
    if (changed) next
    
    # ---- 2) Try SPLIT: best (largest gain) feasible split ----
    split_stats <- lapply(1:K, function(k) {
      bs <- best_split(k, strata_id, summ)
      if (!isTRUE(bs$ok)) return(NULL)
      c(k = k, cut = bs$cut, gain = bs$gain)
    })
    split_stats <- split_stats[!vapply(split_stats, is.null, logical(1))]
    
    if (length(split_stats) > 0) {
      S <- do.call(rbind, split_stats)
      i_best <- which.max(S[, "gain"])
      k_best <- S[i_best, "k"]
      cut_best <- S[i_best, "cut"]
      gain_best <- S[i_best, "gain"]
      
      if (verbose) message(sprintf(
        "Iter %d: SPLIT stratum %d at y<=%.4g (gain=%.4f)",
        iter, k_best, cut_best, gain_best
      ))
      strata_id <- apply_split(k_best, cut_best, strata_id)
      changed <- TRUE
    }
    
    if (!changed) {
      if (verbose) message(sprintf("No merge/split triggered at iter %d; stopping.", iter))
      break
    }
  }
  
  summ_final <- strata_summary(strata_id)
  
  # breaks: y_max per stratum (monotone by construction)
  break_vec <- c(min(y, na.rm = TRUE), summ_final$y_max)
  
  list(
    strata_id = strata_id,
    K_final = max(strata_id),
    breaks = break_vec,
    summary = summ_final,
    params = list(
      y_col = y_col,
      K_init = K_init,
      min_size = min_size,
      merge_tol = merge_tol,
      split_gain = split_gain,
      split_candidates = split_candidates,
      max_iter = max_iter
    )
  )
}

# (0.25, 0.25)
res <- split_merge_strata_gm(
  df = dat,
  feature_cols = setdiff(names(dat), "y"),
  y_col = "y",
  K_init =5,
  min_size = 80,
  merge_tol = 0.25,
  split_gain = 0.25,
  split_candidates = 9,
  verbose = TRUE
)

table(res$strata_id)
res$summary
res$breaks


plot(dat$x, dat$y,
     pch = 16, cex = 0.5, col = "black",
     main = sprintf("Strata cuts on y"),
     xlab = "x", ylab = "y")
grid()

# peak
peak_x <- -0.4
peak_y <- f(peak_x)
points(peak_x, peak_y, col = "red", pch = 19, cex = 1.2)
text(peak_x, peak_y, labels = paste0("Peak at x=", peak_x), pos = 3, col = "red")

brks <- res$breaks
K <- length(brks) - 1
cols <- hcl.colors(K, "Dark 3")   

abline(h = brks, lwd = 1.4, col = cols, lty = 2)



# Assign class/stratum label based on above partition:
dat$y_class <- cut(
  dat$y,
  breaks = res$breaks,
  include.lowest = TRUE,
  right = TRUE,
  labels = FALSE
) - 1

# check counts match
table(dat$y_class)
res$summary$n

# Subdata: 
source('/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive5.R')
df <- dat
subsample_size <- 500
X <- as.matrix(df$x)
weight_list <- compute_weights_adaptive5(
  df = dat,
  feature_cols = setdiff(names(dat), c("y", "y_class")),
  n_total = 500,
  class_col = "y_class"
)

weight_list$W_gm
weight_list$W_l2
weight_list$W_y

N = 2500
ratio <- subsample_size/N

unif_wts <- rep(1/N, N)

# sp: (with uniform weights)
out_unif <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = unif_wts, p = 1)
sp_idx_unif <- out_unif$idx_D1
sp_df_unif <- df[sp_idx_unif,]
plot(sp_df_unif$x, sp_df_unif$y)

# BM-l2
out_l2 <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_l2, p = 1) # p = 1 in this case
wsup_idx_l2 <- out_l2$idx_D1
wsup_df_l2 <- df[wsup_idx_l2, ]
#sqrt
out_sqrt <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_sqrt, p = 1)
wsup_idx_sqrt <- out_sqrt$idx_D1
wsup_df_sqrt <- df[wsup_idx_sqrt, ]
# prop
out_prop <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_prop, p = 1)
wsup_idx_prop <- out_prop$idx_D1
wsup_df_prop <- df[wsup_idx_prop, ]
# y variance
out_y <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_y, p = 1)
wsup_idx_y <- out_y$idx_D1
wsup_df_y <- df[wsup_idx_y, ]
#geometric mean of y&x variance:
out_xy <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_gm, p = 1)
wsup_idx_xy <- out_xy$idx_D1
wsup_df_xy <- df[wsup_idx_xy, ]

# distribution:
table(dat$y_class)
table(wsup_df_y$y_class)
table(wsup_df_l2$y_class)
table(wsup_df_sqrt$y_class)
table(wsup_df_prop$y_class)
table(wsup_df_xy$y_class)


# plot:

library(ggplot2)
library(gridExtra)

# common y breaks
brks <- res$breaks

# common limits (keeps panels comparable)
x_lim <- range(dat$x, na.rm = TRUE)
y_lim <- range(dat$y, na.rm = TRUE)

plot_with_strata_lines_labeled <- function(df_plot, title, brks,
                                           show_labels = TRUE,
                                           point_size = 0.55,
                                           alpha = 0.85,
                                           x_lim = NULL,
                                           y_lim = NULL) {
  
  K <- length(brks) - 1
  strata_cols <- hcl.colors(K, "Dark 3")
  
  # line positions = internal breaks only (exclude min)
  line_df <- data.frame(
    yline = brks[-1],
    class = factor(0:(K - 1))
  )
  
  # label positions = midpoints of each stratum interval
  annot_df <- data.frame(
    y_mid = (head(brks, -1) + tail(brks, -1)) / 2,
    class = factor(0:(K - 1))
  )
  
  p <- ggplot(df_plot, aes(x = x, y = y)) +
    geom_point(color = "black", size = point_size, alpha = alpha) +
    
    # strata cut lines (colored, but points remain black)
    geom_hline(
      data = line_df,
      aes(yintercept = yline, color = class),
      linetype = "dashed",
      linewidth = 1,
      inherit.aes = FALSE
    ) +
    scale_color_manual(values = strata_cols, drop = FALSE) +
    labs(title = title, x = "x", y = "y") +
    theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold"),
      panel.grid.minor = element_blank(),
      legend.position = "none"
    )
  
  # optional class labels printed on the left
  if (isTRUE(show_labels)) {
    p <- p +
      geom_text(
        data = annot_df,
        aes(x = -Inf, y = y_mid, label = paste0("class ", class), color = class),
        hjust = -0.05,
        vjust = 0.5,
        size = 3.6,
        inherit.aes = FALSE
      )
  }
  
  if (!is.null(x_lim) && !is.null(y_lim)) {
    p <- p + coord_cartesian(xlim = x_lim, ylim = y_lim)
  }
  
  p
}


# 6 components:
p_orig <- plot_with_strata_lines_labeled(
  dat,
  title = sprintf("Full data (N=%d) + strata cuts (K=%d)", nrow(dat), length(res$breaks) - 1),
  brks = brks,
  point_size = 0.40,
  alpha = 0.75,
  x_lim = x_lim,
  y_lim = y_lim
)

p_y <- plot_with_strata_lines_labeled(
  wsup_df_y,
  title = "Subsample (n=500): Y-only variance",
  brks = brks,
  point_size = 0.90,
  alpha = 0.90,
  x_lim = x_lim,
  y_lim = y_lim
)

p_l2 <- plot_with_strata_lines_labeled(
  wsup_df_l2,
  title = "Subsample (n=500): BM-L2",
  brks = brks,
  point_size = 0.90,
  alpha = 0.90,
  x_lim = x_lim,
  y_lim = y_lim
)

p_sqrt <- plot_with_strata_lines_labeled(
  wsup_df_sqrt,
  title = "Subsample (n=500): Sqrt allocation",
  brks = brks,
  point_size = 0.90,
  alpha = 0.90,
  x_lim = x_lim,
  y_lim = y_lim
)

p_prop <- plot_with_strata_lines_labeled(
  wsup_df_prop,
  title = "Subsample (n=500): Proportional",
  brks = brks,
  point_size = 0.90,
  alpha = 0.90,
  x_lim = x_lim,
  y_lim = y_lim
)

p_xy <- plot_with_strata_lines_labeled(
  wsup_df_xy,
  title = "Subsample (n=500): GM (Sqrl2 × Y)",
  brks = brks,
  point_size = 0.90,
  alpha = 0.90,
  x_lim = x_lim,
  y_lim = y_lim
)

grid.arrange(p_orig, p_y, p_xy, p_l2, p_sqrt, p_prop, ncol = 3)





