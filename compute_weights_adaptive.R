# This is the adaptive version
# With additional step of checking if the constraint (ni <= Ni) is violated, otherwise we would use the unconstrained versin of computing the weights
source('/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/optimize_lnorm.R')
source('/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/optimize_sqrt.R')

compute_weights_adaptive <- function(df, feature_cols, n_total) {
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), "y")
  }
  
  #class_labels <- levels(df$y)
  class_labels <- sort(unique(df$y))
  N_vec <- sapply(class_labels, function(cl) sum(df$y == cl))
  
  # Compute dispersion measures
  sigma_sqrl2_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    sqrt(mean(diag(var(class_X))))  # Trace-based L2 dispersion
  })
  
  sigma_l2_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    dist_mat <- as.matrix(dist(class_X, method = "euclidean"))  # Pairwise L2
    sqrt(sum(dist_mat)) / nrow(class_X)
  })
  
  # Compute denominators for each method
  denom_sqrl2 <- sum(sqrt(N_vec) * sigma_sqrl2_vec)
  denom_l2 <- sum(sqrt(N_vec) * sigma_l2_vec)
  denom_sqrt <- sum(sqrt(N_vec))
  
  # Unconstrained allocations
  n_sqrl2_unconstr <- n_total * (sqrt(N_vec) * sigma_sqrl2_vec) / denom_sqrl2
  n_l2_unconstr <- n_total * (sqrt(N_vec) * sigma_l2_vec) / denom_l2
  n_sqrt_unconstr <- n_total * sqrt(N_vec) / denom_sqrt
  
  # Check if constraints are violated
  use_opt_sqrl2 <- any(n_sqrl2_unconstr > N_vec)
  use_opt_l2 <- any(n_l2_unconstr > N_vec)
  use_opt_sqrt <- any(n_sqrt_unconstr > N_vec)
  
  # Choose optimal or unconstrained allocations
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
  
  # Normalize to get class-level weights
  w_sqrl2_vec <- n_sqrl2_vec / n_total
  w_l2_vec <- n_l2_vec / n_total
  w_sqrt_vec <- n_sqrt_vec / n_total
  
  # Convert to unit-level weights
  W_sqrl2 <- W_l2 <- W_sqrt <- numeric(nrow(df))
  for (k in seq_along(class_labels)) {
    cl <- class_labels[k]
    idx <- df$y == cl
    W_sqrl2[idx] <- w_sqrl2_vec[k] / N_vec[k]
    W_l2[idx] <- w_l2_vec[k] / N_vec[k]
    W_sqrt[idx] <- w_sqrt_vec[k] / N_vec[k]
  }
  
  W_prop <- rep(1 / nrow(df), nrow(df))
  
  return(list(
    W_sqrl2 = W_sqrl2,
    W_l2 = W_l2,
    W_sqrt = W_sqrt,
    W_prop = W_prop
  ))
}
