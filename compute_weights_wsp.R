# This is the original version (did not handle the inequaltiy constraints)
# This is the original version (did not handle the inequality constraints)

compute_weights_wsp <- function(df, feature_cols, n) {
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), "y")
  }
  X <- as.matrix(df[, feature_cols])
  class_labels <- levels(df$y)
  K <- length(class_labels)
  N_vec <- sapply(class_labels, function(cl) sum(df$y == cl))
  
  # sqr-L2 sigma: sqrt(mean trace of covariance matrix)
  sigma_sqrl2_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    sqrt(mean(diag(var(class_X))))
  })
  
  # L2 sigma: sqrt(sum of pairwise Euclidean distances) / N
  sigma_l2_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    dist_mat <- as.matrix(dist(class_X, method = "euclidean"))
    sqrt(sum(dist_mat)) / nrow(class_X)
  })
  
  # Denominators for class-level weights
  denom_sqrl2 <- sum(sqrt(N_vec) * sigma_sqrl2_vec)
  denom_l2 <- sum(sqrt(N_vec) * sigma_l2_vec)
  denom_sqrt <- sum(sqrt(N_vec))
  
  # Class-level allocation sample size
  n_sqrl2_vec <- n * (sqrt(N_vec) * sigma_sqrl2_vec) / denom_sqrl2
  n_l2_vec <- n * (sqrt(N_vec) * sigma_l2_vec) / denom_l2
  n_sqrt_vec <- n * sqrt(N_vec) / denom_sqrt
  
  # Convert back to weights: 
  w_sqrl2_vec <- n_sqrl2_vec / n
  w_l2_vec <- n_l2_vec / n
  w_sqrt_vec <- n_sqrt_vec / n
  
  # Allocate unit-level weights
  W_sqrl2 <- numeric(nrow(df))
  W_l2 <- numeric(nrow(df))
  W_sqrt <- numeric(nrow(df))
  
  for (k in seq_along(class_labels)) {
    cl <- class_labels[k]
    idx <- df$y == cl
    W_sqrl2[idx] <- w_sqrl2_vec[k] / N_vec[k]
    W_l2[idx] <- w_l2_vec[k] / N_vec[k]
    W_sqrt[idx] <- w_sqrt_vec[k] / N_vec[k]
  }
  
  # Proportional weights (uniform over full population)
  W_prop <- rep(1 / nrow(df), nrow(df))
  
  # Return all weight types
  list(
    W_sqrl2 = W_sqrl2,
    W_l2 = W_l2,
    W_sqrt = W_sqrt,
    W_prop = W_prop
  )
}
