# dependencies:
# source(".../optimize_lnorm.R")
# source(".../optimize_sqrt.R")

compute_weights_adaptive3 <- function(
    df,
    feature_cols = NULL,
    n_total,
    y_col = "y",
    # regression (numeric y) → how to create strata
    stratify = c("auto", "quantile", "ckmeans", "none"),
    K = 4,
    probs = NULL,
    ckmeans_pkg = "Ckmeans.1d.dp",
    # dispersion options on X
    use_pairwise_L2 = TRUE,
    pairwise_cap = 1500,
    # NEW: dispersion on y within strata
    y_dispersion = c("none","sd","var"),  # "sd" or "var" (we take sqrt for "var")
    verbose = TRUE
) {
  stopifnot(y_col %in% colnames(df))
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), y_col)
  }
  if (length(feature_cols) == 0L) stop("No feature columns provided.")
  if (missing(n_total) || is.null(n_total)) stop("Please pass `n_total=...`.")
  
  y_dispersion <- match.arg(y_dispersion)
  stratify <- match.arg(stratify)
  
  # ---- 0) Build class labels from y (factor stays; numeric gets binned) ----
  y <- df[[y_col]]
  if (is.factor(y) || is.character(y)) {
    y_class <- factor(as.integer(factor(y)) - 1)  # reindex 0..K-1 (K here = #levels)
  } else if (is.numeric(y)) {
    if (stratify == "none") {
      stop("For numeric y with stratify='none', provide your own strata labels in ", y_col, ".")
    }
    if (stratify %in% c("auto","quantile")) {
      if (is.null(probs)) probs <- seq(0, 1, length.out = K + 1)
      cuts <- unique(quantile(y, probs = probs, na.rm = TRUE, names = FALSE))
      if (length(cuts) < 2) stop("Not enough unique quantile cutpoints to form bins.")
      y_class_tmp <- cut(y, breaks = cuts, include.lowest = TRUE, right = TRUE, dig.lab = 10)
      y_class <- factor(as.integer(y_class_tmp) - 1,
                        levels = 0:(length(levels(y_class_tmp)) - 1))
    } else if (stratify == "ckmeans") {
      if (!requireNamespace(ckmeans_pkg, quietly = TRUE)) {
        stop("Package '", ckmeans_pkg, "' not installed. Install it or use stratify='quantile'.")
      }
      ck <- getFromNamespace("Ckmeans.1d.dp", ckmeans_pkg)
      fit <- ck(y, k = K)
      y_class <- factor(fit$cluster - 1, levels = 0:(K-1))
    } else {
      stop("Unknown stratify: ", stratify)
    }
  } else {
    stop("Unsupported y type: ", class(y))
  }
  
  df$.class <- y_class
  
  # ---- 1) Counts ----
  class_labels <- levels(df$.class)
  N_vec <- sapply(class_labels, function(cl) sum(df$.class == cl))
  if (any(N_vec == 0L)) {
    keep <- N_vec > 0
    class_labels <- class_labels[keep]
    df$.class <- droplevels(df$.class)
    N_vec <- N_vec[keep]
  }
  
  # ---- 2) Dispersions on X ----
  safe_trace_sd <- function(X) {
    if (nrow(X) <= 1) return(0)
    V <- stats::var(X)
    if (anyNA(V)) return(0)
    Vmat <- as.matrix(V)
    sqrt(mean(diag(Vmat)))
  }
  pairwise_disp <- function(X) {
    n <- nrow(X)
    if (n <= 1) return(0)
    if (n > pairwise_cap) {
      idx <- sample.int(n, pairwise_cap)
      X <- X[idx, , drop = FALSE]
      n <- nrow(X)
    }
    d <- stats::dist(X, method = "euclidean")
    sqrt(sum(d)) / n
  }
  
  sigma_sqrl2_vec <- sapply(class_labels, function(cl) {
    Xk <- df[df$.class == cl, feature_cols, drop = FALSE]
    safe_trace_sd(Xk)
  })
  
  sigma_l2_vec <- sapply(class_labels, function(cl) {
    if (!use_pairwise_L2) return(0)
    Xk <- df[df$.class == cl, feature_cols, drop = FALSE]
    pairwise_disp(Xk)
  })
  
  # ---- 2b) NEW: dispersion on y (within strata) ----
  if (y_dispersion != "none" && !is.numeric(y)) {
    stop("y_dispersion='", y_dispersion, "' requires numeric y (regression).")
  }
  sigma_y_vec <- switch(
    y_dispersion,
    "none" = rep(0, length(class_labels)),
    "sd"   = sapply(class_labels, function(cl) {
      yk <- y[df$.class == cl]; if (length(yk) <= 1) 0 else stats::sd(yk, na.rm = TRUE)
    }),
    "var"  = sapply(class_labels, function(cl) {
      yk <- y[df$.class == cl]; if (length(yk) <= 1) 0 else sqrt(stats::var(yk, na.rm = TRUE))
    })
  )
  
  # ---- 3) Unconstrained allocations ----
  eps <- .Machine$double.eps
  denom_sqrl2 <- sum(sqrt(N_vec) * sigma_sqrl2_vec) + eps
  denom_l2    <- sum(sqrt(N_vec) * sigma_l2_vec)    + eps
  denom_sqrt  <- sum(sqrt(N_vec))                   + eps
  denom_y     <- sum(sqrt(N_vec) * sigma_y_vec)     + eps  # NEW
  
  n_sqrl2_unconstr <- n_total * (sqrt(N_vec) * sigma_sqrl2_vec) / denom_sqrl2
  n_l2_unconstr    <- n_total * (sqrt(N_vec) * sigma_l2_vec)    / denom_l2
  n_sqrt_unconstr  <- n_total *  sqrt(N_vec)                    / denom_sqrt
  n_y_unconstr     <- n_total * (sqrt(N_vec) * sigma_y_vec)     / denom_y     # NEW
  
  # ---- 4) Constraint checks ----
  use_opt_sqrl2 <- any(n_sqrl2_unconstr > N_vec, na.rm = TRUE)
  use_opt_l2    <- any(n_l2_unconstr    > N_vec, na.rm = TRUE)
  use_opt_sqrt  <- any(n_sqrt_unconstr  > N_vec, na.rm = TRUE)
  use_opt_y     <- any(n_y_unconstr     > N_vec, na.rm = TRUE)  # NEW
  
  n_sqrl2_vec <- if (use_opt_sqrl2) {
    if (verbose) message("Sqrl2: Using KKT-constrained optimization")
    optimize_lnorm(N_vec, sigma_sqrl2_vec, n_total)$n_opt
  } else {
    if (verbose) message("Sqrl2: Using unconstrained allocation")
    n_sqrl2_unconstr
  }
  
  n_l2_vec <- if (use_opt_l2) {
    if (verbose) message("L2 (pairwise): Using KKT-constrained optimization")
    optimize_lnorm(N_vec, sigma_l2_vec, n_total)$n_opt
  } else {
    if (verbose) message("L2 (pairwise): Using unconstrained allocation")
    n_l2_unconstr
  }
  
  n_sqrt_vec <- if (use_opt_sqrt) {
    if (verbose) message("Sqrt: Using KKT-constrained optimization")
    optimize_sqrt(N_vec, n_total)$n_opt
  } else {
    if (verbose) message("Sqrt: Using unconstrained allocation")
    n_sqrt_unconstr
  }
  
  # NEW: y-dispersion allocation
  n_y_vec <- if (y_dispersion == "none") {
    rep(0, length(N_vec))
  } else if (use_opt_y) {
    if (verbose) message("Y-disp: Using KKT-constrained optimization")
    optimize_lnorm(N_vec, sigma_y_vec, n_total)$n_opt
  } else {
    if (verbose) message("Y-disp: Using unconstrained allocation")
    n_y_unconstr
  }
  
  # ---- 5) Class-level weights → unit-level weights ----
  w_sqrl2_vec <- n_sqrl2_vec / n_total
  w_l2_vec    <- n_l2_vec    / n_total
  w_sqrt_vec  <- n_sqrt_vec  / n_total
  w_y_vec     <- if (y_dispersion == "none") rep(0, length(N_vec)) else n_y_vec / n_total  # NEW
  
  W_sqrl2 <- W_l2 <- W_sqrt <- W_ydisp <- numeric(nrow(df))  # NEW W_ydisp
  for (k in seq_along(class_labels)) {
    cl <- class_labels[k]; idx <- df$.class == cl
    W_sqrl2[idx] <- w_sqrl2_vec[k] / N_vec[k]
    W_l2[idx]    <- w_l2_vec[k]    / N_vec[k]
    W_sqrt[idx]  <- w_sqrt_vec[k]  / N_vec[k]
    if (y_dispersion != "none") {
      W_ydisp[idx] <- w_y_vec[k] / N_vec[k]
    }
  }
  W_prop <- rep(1 / nrow(df), nrow(df))
  
  out <- list(
    W_sqrl2 = W_sqrl2,
    W_l2    = W_l2,
    W_sqrt  = W_sqrt,
    W_prop  = W_prop,
    W_ydisp = if (y_dispersion == "none") NULL else W_ydisp,  # NEW
    class_labels = class_labels,
    class_sizes  = setNames(as.integer(N_vec), class_labels),
    y_class      = df$.class,
    params = list(
      y_col = y_col, stratify = stratify, K = K, probs = probs,
      use_pairwise_L2 = use_pairwise_L2, pairwise_cap = pairwise_cap,
      y_dispersion = y_dispersion
    )
  )
  return(out)
}
