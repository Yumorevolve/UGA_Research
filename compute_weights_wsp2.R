compute_weights_wsp2 <- function(df, feature_cols, n) {
  df = df_sparse
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), "y")
  }
  
  X <- as.matrix(df[, feature_cols])
  class_labels <- levels(df$y)
  K <- length(class_labels)
  N_vec <- sapply(class_labels, function(cl) sum(df$y == cl))
  
  # L2 sigma: sqrt(mean trace of covariance matrix)
  sigma_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    sqrt(mean(diag(var(class_X))))
  })
  
  # L1 sigma: sqrt(sum of pairwise L1 distances) / N
  sigma_l1_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    dist_mat <- as.matrix(dist(class_X, method = "manhattan"))
    sqrt(sum(dist_mat)) / nrow(class_X)
  })
  
  # Denominators
  denom_l1 <- sum(sqrt(N_vec) * sigma_l1_vec)
  denom_l2 <- sum(sqrt(N_vec) * sigma_vec)
  denom_sqrt <- sum(sqrt(N_vec))
  
  # Unclipped allocations
  n_l1_raw <- n * (sqrt(N_vec) * sigma_l1_vec) / denom_l1
  n_l2_raw <- n * (sqrt(N_vec) * sigma_vec) / denom_l2
  n_sqrt_raw <- n * sqrt(N_vec) / denom_sqrt
  
  # Reallocate with constraint 1 <= n_j <= N_j
  reallocate <- function(n_vec_raw) {
    n_vec <- pmax(pmin(n_vec_raw, N_vec), 1)
    fixed <- (n_vec == 1) | (n_vec == N_vec)
    total_fixed <- sum(n_vec[fixed])
    n_remaining <- n - total_fixed
    if (n_remaining > 0 && any(!fixed)) {
      prop <- n_vec_raw[!fixed] / sum(n_vec_raw[!fixed])
      n_vec[!fixed] <- pmin(N_vec[!fixed], pmax(1, round(prop * n_remaining)))
    }
    return(n_vec)
  }
  
  n_l1_vec <- reallocate(n_l1_raw)
  n_l2_vec <- reallocate(n_l2_raw)
  n_sqrt_vec <- reallocate(n_sqrt_raw)
  
  # Convert back to weights
  w_l1_vec <- n_l1_vec / n
  w_l2_vec <- n_l2_vec / n
  w_sqrt_vec <- n_sqrt_vec / n
  
  # Unit-level weights
  W_l1 <- numeric(nrow(df))
  W_l2 <- numeric(nrow(df))
  W_sqrt <- numeric(nrow(df))
  
  for (k in seq_along(class_labels)) {
    cl <- class_labels[k]
    idx <- df$y == cl
    W_l1[idx] <- w_l1_vec[k] / N_vec[k]
    W_l2[idx] <- w_l2_vec[k] / N_vec[k]
    W_sqrt[idx] <- w_sqrt_vec[k] / N_vec[k]
  }
  
  # Normalize to sum 1
  W_l1 <- W_l1 / sum(W_l1)
  W_l2 <- W_l2 / sum(W_l2)
  W_sqrt <- W_sqrt / sum(W_sqrt)
  
  W_prop <- rep(1 / nrow(df), nrow(df))
  
  list(
    W_l1 = W_l1,
    W_l2 = W_l2,
    W_sqrt = W_sqrt,
    W_prop = W_prop
  )
}
