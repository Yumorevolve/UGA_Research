# --- deps you already have ---
source('/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/optimize_lnorm.R')
source('/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/optimize_sqrt.R')

# ---------------------------------------------------------------
# Adaptive class weights with KKT check
#   - Sqrl2: high-d safe (no p×p covariance)
#   - L2: keep your original exact pairwise dist() formula (unchanged)
# ---------------------------------------------------------------
compute_weights_adaptive4 <- function(df, feature_cols = NULL, n_total) {
  
  # 0) columns
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), "y")
  }
  stopifnot("y" %in% colnames(df))
  
  # 1) class sizes
  class_labels <- sort(unique(df$y))
  N_vec <- vapply(class_labels, function(cl) sum(df$y == cl), numeric(1))
  K <- length(class_labels)
  N <- nrow(df)
  if (N == 0L || K == 0L) {
    return(list(W_sqrl2 = numeric(0), W_l2 = numeric(0), W_sqrt = numeric(0), W_prop = numeric(0)))
  }
  
  # -------------------------------------------------------------
  # Sqrl2 helper (CHANGED): compute sqrt(mean(diag(var))) without forming p×p covariance
  # This matches Algorithm 1 line 3 exactly:
  #   sqrt( (1/d) * sum_k Var(X^(k) | y=ell) )
  # -------------------------------------------------------------
  safe_mean_trace <- function(X) {
    n <- nrow(X)
    if (is.null(n) || n <= 1) return(0)
    
    # column variances only (O(np), no p^2 memory)
    v <- tryCatch(apply(X, 2, stats::var), error = function(e) NA_real_)
    if (all(!is.finite(v))) return(0)
    
    v[!is.finite(v)] <- 0
    sqrt(mean(v))
  }
  
  sigma_sqrl2_vec <- vapply(class_labels, function(cl) {
    Xc <- as.matrix(df[df$y == cl, feature_cols, drop = FALSE])
    safe_mean_trace(Xc)
  }, numeric(1))
  
  # -------------------------------------------------------------
  # L2 dispersion (UNCHANGED): your exact pairwise dist() formula
  # -------------------------------------------------------------
  sigma_l2_vec <- vapply(class_labels, function(cl) {
    Xc <- as.matrix(df[df$y == cl, feature_cols, drop = FALSE])
    n  <- nrow(Xc)
    if (n <= 1) return(0)
    d  <- stats::dist(Xc, method = "euclidean")   # length n*(n-1)/2
    sig <- sqrt(2 * sum(d)) / n
    if (!is.finite(sig)) sig <- 0
    sig
  }, numeric(1))
  
  # sqrt-rule dispersion doesn't need sigma
  denom_sqrl2 <- sum(sqrt(N_vec) * sigma_sqrl2_vec)
  denom_l2    <- sum(sqrt(N_vec) * sigma_l2_vec)
  denom_sqrt  <- sum(sqrt(N_vec))
  if (denom_sqrt <= 0) denom_sqrt <- 1
  
  # unconstrained allocations
  n_sqrl2_unconstr <- if (denom_sqrl2 > 0) {
    n_total * (sqrt(N_vec) * sigma_sqrl2_vec) / denom_sqrl2
  } else {
    n_total * sqrt(N_vec) / denom_sqrt
  }
  
  n_l2_unconstr <- if (denom_l2 > 0) {
    n_total * (sqrt(N_vec) * sigma_l2_vec) / denom_l2
  } else {
    n_total * sqrt(N_vec) / denom_sqrt
  }
  
  n_sqrt_unconstr <- n_total * sqrt(N_vec) / denom_sqrt
  
  # constraint check (n_i <= N_i)
  use_opt_sqrl2 <- any(n_sqrl2_unconstr > N_vec + 1e-12)
  use_opt_l2    <- any(n_l2_unconstr    > N_vec + 1e-12)
  use_opt_sqrt  <- any(n_sqrt_unconstr  > N_vec + 1e-12)
  
  # choose optimal (KKT) or unconstrained
  n_sqrl2_vec <- if (use_opt_sqrl2) {
    message("Sqrl2: Using KKT-constrained optimization")
    optimize_lnorm(N_vec, sigma_sqrl2_vec, n_total)$n_opt
  } else {
    message("Sqrl2: Using unconstrained allocation")
    n_sqrl2_unconstr
  }
  
  n_l2_vec <- if (use_opt_l2) {
    message("L2 (pairwise): Using KKT-constrained optimization")
    optimize_lnorm(N_vec, sigma_l2_vec, n_total)$n_opt
  } else {
    message("L2 (pairwise): Using unconstrained allocation")
    n_l2_unconstr
  }
  
  n_sqrt_vec <- if (use_opt_sqrt) {
    message("Sqrt: Using KKT-constrained optimization")
    optimize_sqrt(N_vec, n_total)$n_opt
  } else {
    message("Sqrt: Using unconstrained allocation")
    n_sqrt_unconstr
  }
  
  # normalize to class-level weights
  w_sqrl2_vec <- n_sqrl2_vec / n_total
  w_l2_vec    <- n_l2_vec    / n_total
  w_sqrt_vec  <- n_sqrt_vec  / n_total
  
  # unit-level weights
  W_sqrl2 <- W_l2 <- W_sqrt <- numeric(N)
  for (k in seq_along(class_labels)) {
    cl  <- class_labels[k]
    idx <- df$y == cl
    Nk  <- N_vec[k]
    denom_unit <- if (Nk > 0) Nk else 1
    W_sqrl2[idx] <- w_sqrl2_vec[k] / denom_unit
    W_l2[idx]    <- w_l2_vec[k]    / denom_unit
    W_sqrt[idx]  <- w_sqrt_vec[k]  / denom_unit
  }
  W_prop <- rep(1 / N, N)
  
  list(
    W_sqrl2 = W_sqrl2,
    W_l2    = W_l2,
    W_sqrt  = W_sqrt,
    W_prop  = W_prop
  )
}
