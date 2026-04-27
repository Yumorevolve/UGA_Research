source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/optimize_lnorm.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/optimize_sqrt.R")

compute_weights_opt <- function(df, feature_cols, n_total) {
  if (is.null(feature_cols)) {
    feature_cols <- setdiff(colnames(df), "y")
  }
  X <- as.matrix(df[, feature_cols])
  class_labels <- levels(df$y)
  K <- length(class_labels)
  N_vec <- sapply(class_labels, function(cl) sum(df$y == cl))
  
  # L2: pooled sigma (sqrt(mean trace of cov matrix)) per class
  sigma_l2_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    sqrt(mean(diag(var(class_X))))
  })
  
  # L1: pairwise Manhattan distance per class 
  sigma_l1_vec <- sapply(class_labels, function(cl) {
    class_X <- df[df$y == cl, feature_cols, drop = FALSE]
    dist_mat <- as.matrix(dist(class_X, method = "manhattan"))
    sqrt(sum(dist_mat)) / nrow(class_X)
  })
  
  # --- Optimized class-level sample sizes ---
  n_l1_vec <- optimize_lnorm(N_vec, sigma_l1_vec, n_total)$n_opt
  n_l2_vec <- optimize_lnorm(N_vec, sigma_l2_vec, n_total)$n_opt
  n_sqrt_vec <- optimize_sqrt(N_vec, n_total)$n_opt
  
  # Convert to weights = class-level proportion / class size
  w_l1_vec <- n_l1_vec / n_total
  w_l2_vec <- n_l2_vec / n_total
  w_sqrt_vec <- n_sqrt_vec / n_total
  
  # Allocate unit-level weights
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
  
  # Proportional weights (uniform over full population)
  W_prop <- rep(1 / nrow(df), nrow(df))
  
  return(list(
    W_l1 = W_l1,
    W_l2 = W_l2,
    W_sqrt = W_sqrt,
    W_prop = W_prop
  ))
}
