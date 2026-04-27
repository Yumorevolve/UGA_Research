compute_weights_wsp3 <- function(df, feature_cols, n) {
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), "y")
  }
  df <- df_sparse
  
  X <- as.matrix(df[, feature_cols])
  class_labels <- levels(df$y)
  N_vec <- sapply(class_labels, function(cl) sum(df$y == cl))
  names(N_vec) <- class_labels
  
  sigma_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    sqrt(mean(diag(var(class_X))))
  })
  
  sigma_l1_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    dist_mat <- as.matrix(dist(class_X, method = "manhattan"))
    sqrt(sum(dist_mat)) / nrow(class_X)
  })
  
  denom_l1 <- sum(sqrt(N_vec) * sigma_l1_vec)
  denom_l2 <- sum(sqrt(N_vec) * sigma_vec)
  denom_sqrt <- sum(sqrt(N_vec))
  
  n_l1_raw <- n * (sqrt(N_vec) * sigma_l1_vec) / denom_l1
  n_l2_raw <- n * (sqrt(N_vec) * sigma_vec) / denom_l2
  n_sqrt_raw <- n * sqrt(N_vec) / denom_sqrt
  
  reallocate <- function(n_raw, N_vec, n_total) {
    n_raw <- n_l1_raw
    n_total <- n
    n_vec <- pmin(pmax(n_raw, 1), N_vec)
    fixed <- (n_vec == 1) | (n_vec == N_vec)
    total_fixed <- sum(n_vec[fixed])
    n_remain <- n_total - total_fixed
    if (n_remain > 0 && any(!fixed)) {
      prop <- n_raw[!fixed] / sum(n_raw[!fixed])
      n_adjusted <- floor(prop * n_remain)
      diff <- n_remain - sum(n_adjusted)
      if (diff > 0) {
        idx <- order(prop - n_adjusted / n_remain, decreasing = TRUE)
        n_adjusted[idx[seq_len(diff)]] <- n_adjusted[idx[seq_len(diff)]] + 1
      }
      n_vec[!fixed] <- pmin(N_vec[!fixed], pmax(1, n_adjusted))
    }
    return(round(n_vec))  # ✅ round at the end
  }
  
  n_l1_vec <- reallocate(n_l1_raw, N_vec, n)
  n_l2_vec <- reallocate(n_l2_raw, N_vec, n)
  n_sqrt_vec <- reallocate(n_sqrt_raw, N_vec, n)
  
  w_l1_vec <- n_l1_vec / n
  w_l2_vec <- n_l2_vec / n
  w_sqrt_vec <- n_sqrt_vec / n
  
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
