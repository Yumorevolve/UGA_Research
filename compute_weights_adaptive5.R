# This is used together with split+merge 
# Created on 1/23/2026

compute_weights_adaptive5 <- function(df, feature_cols = NULL, n_total,
                                      class_col = "y") {
  
  # 0) columns
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), c(class_col))
  }
  stopifnot(class_col %in% colnames(df))
  stopifnot("y" %in% colnames(df))  # needed for sigma_y
  
  # 1) class sizes
  class_labels <- sort(unique(df[[class_col]]))
  N_vec <- vapply(class_labels, function(cl) sum(df[[class_col]] == cl), numeric(1))
  K <- length(class_labels)
  N <- nrow(df)
  
  if (N == 0L || K == 0L) {
    return(list(
      W_sqrl2 = numeric(0),
      W_l2    = numeric(0),
      W_y     = numeric(0),
      W_gm    = numeric(0),
      W_sqrt  = numeric(0),
      W_prop  = numeric(0)
    ))
  }
  
  # -------------------------------------------------------------
  # Sqrl2 helper: sqrt(mean(diag(var))) without forming p×p covariance
  # -------------------------------------------------------------
  safe_mean_trace <- function(X) {
    n <- nrow(X)
    if (is.null(n) || n <= 1) return(0)
    v <- tryCatch(apply(X, 2, stats::var), error = function(e) NA_real_)
    if (all(!is.finite(v))) return(0)
    v[!is.finite(v)] <- 0
    sqrt(mean(v))
  }
  
  # -------------------------------------------------------------
  # sigma_x (Sqrl2) within class
  # -------------------------------------------------------------
  sigma_sqrl2_vec <- vapply(class_labels, function(cl) {
    Xc <- as.matrix(df[df[[class_col]] == cl, feature_cols, drop = FALSE])
    safe_mean_trace(Xc)
  }, numeric(1))
  
  # -------------------------------------------------------------
  # sigma_x (L2 pairwise) within class  [KEPT]
  # -------------------------------------------------------------
  sigma_l2_vec <- vapply(class_labels, function(cl) {
    Xc <- as.matrix(df[df[[class_col]] == cl, feature_cols, drop = FALSE])
    n  <- nrow(Xc)
    if (n <= 1) return(0)
    d  <- stats::dist(Xc, method = "euclidean")
    sig <- sqrt(2 * sum(d)) / n
    if (!is.finite(sig)) sig <- 0
    sig
  }, numeric(1))
  
  # -------------------------------------------------------------
  # sigma_y within class: sd(y | class)
  # -------------------------------------------------------------
  sigma_y_vec <- vapply(class_labels, function(cl) {
    yc <- df$y[df[[class_col]] == cl]
    if (length(yc) <= 1) return(0)
    sy <- stats::sd(yc)
    if (!is.finite(sy)) sy <- 0
    sy
  }, numeric(1))
  
  # -------------------------------------------------------------
  # geometric mean sigma within class  [Sqrl2-only GM]
  #   gm = sqrt(sigma_x_sqrl2 * sigma_y)
  # -------------------------------------------------------------
  sigma_gm_vec <- sqrt(pmax(sigma_sqrl2_vec, 0) * pmax(sigma_y_vec, 0))
  
  # sqrt-rule dispersion doesn't need sigma
  denom_sqrt <- sum(sqrt(N_vec))
  if (denom_sqrt <= 0) denom_sqrt <- 1
  
  # helper: produce unit weights from a sigma_vec via lnorm allocation
  alloc_from_sigma <- function(sigma_vec, label = "") {
    denom <- sum(sqrt(N_vec) * sigma_vec)
    
    n_unconstr <- if (denom > 0) {
      n_total * (sqrt(N_vec) * sigma_vec) / denom
    } else {
      n_total * sqrt(N_vec) / denom_sqrt
    }
    
    use_opt <- any(n_unconstr > N_vec + 1e-12)
    
    n_vec <- if (use_opt) {
      if (nzchar(label)) message(label, ": Using KKT-constrained optimization")
      optimize_lnorm(N_vec, sigma_vec, n_total)$n_opt
    } else {
      if (nzchar(label)) message(label, ": Using unconstrained allocation")
      n_unconstr
    }
    
    w_vec <- n_vec / n_total
    
    W <- numeric(N)
    for (k in seq_along(class_labels)) {
      cl  <- class_labels[k]
      idx <- df[[class_col]] == cl
      Nk  <- N_vec[k]
      denom_unit <- if (Nk > 0) Nk else 1
      W[idx] <- w_vec[k] / denom_unit
    }
    
    list(n_vec = n_vec, w_vec = w_vec, W = W)
  }
  
  # X-only (Sqrl2), X-only (L2), Y-only, GM (Sqrl2*Y)
  out_sqrl2 <- alloc_from_sigma(sigma_sqrl2_vec, "Sqrl2 (X-only)")
  out_l2    <- alloc_from_sigma(sigma_l2_vec,    "L2 (X-only)")
  out_y     <- alloc_from_sigma(sigma_y_vec,     "Y-only")
  out_gm    <- alloc_from_sigma(sigma_gm_vec,    "GM (sqrt(Sqrl2*Y))")
  
  # sqrt-rule (no sigma)
  n_sqrt_unconstr <- n_total * sqrt(N_vec) / denom_sqrt
  use_opt_sqrt <- any(n_sqrt_unconstr > N_vec + 1e-12)
  n_sqrt_vec <- if (use_opt_sqrt) {
    message("Sqrt: Using KKT-constrained optimization")
    optimize_sqrt(N_vec, n_total)$n_opt
  } else {
    message("Sqrt: Using unconstrained allocation")
    n_sqrt_unconstr
  }
  w_sqrt_vec <- n_sqrt_vec / n_total
  W_sqrt <- numeric(N)
  for (k in seq_along(class_labels)) {
    cl  <- class_labels[k]
    idx <- df[[class_col]] == cl
    Nk  <- N_vec[k]
    denom_unit <- if (Nk > 0) Nk else 1
    W_sqrt[idx] <- w_sqrt_vec[k] / denom_unit
  }
  
  # baseline
  W_prop <- rep(1 / N, N)
  
  list(
    W_sqrl2 = out_sqrl2$W,
    W_l2    = out_l2$W,
    W_y     = out_y$W,
    W_gm    = out_gm$W,
    W_sqrt  = W_sqrt,
    W_prop  = W_prop,
    
    # optional diagnostics
    class_labels     = class_labels,
    N_vec            = N_vec,
    sigma_sqrl2_vec  = sigma_sqrl2_vec,
    sigma_l2_vec     = sigma_l2_vec,
    sigma_y_vec      = sigma_y_vec,
    sigma_gm_vec     = sigma_gm_vec
  )
}
