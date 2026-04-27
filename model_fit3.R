# =========================
# Packages & sources
# =========================
library(ranger)   # RF
library(class)    # K-NN
library(xgboost)  # XGBoost

source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
#source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/wsup_indices.R")

# =========================
# Fitters (with timings)
# =========================
# wsp applied on X space, and then use idx to select subdata [X,y]

# --- Fit RF on WSUP subsample (subset & train timing) ---
fit_rf_model <- function(df, X, W, subsample_size, num_trees = 100, mtry = NULL) {
  p <- ncol(X); N <- nrow(df); ratio <- subsample_size / N
  
  # TIME subset selection
  t_subset <- Sys.time()
  idx <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = W, p = p)$idx_D1
  subset_elapsed <- as.numeric(difftime(Sys.time(), t_subset, units = "secs"))
  
  df_sub <- df[idx, , drop = FALSE]
  if (is.null(mtry)) mtry <- if (p >= 5) floor(p / 3) else p
  
  # TIME training
  t_train <- Sys.time()
  mdl <- ranger(y ~ ., data = df_sub, num.trees = num_trees, mtry = mtry)
  train_elapsed <- as.numeric(difftime(Sys.time(), t_train, units = "secs"))
  
  # Return object + attributes
  structure(
    list(model = mdl),
    subset_time = subset_elapsed,
    train_time  = train_elapsed,
    subset_idx  = idx
  )
}

# --- Fit XGBoost on WSUP subsample (subset & train timing) ---
fit_xgb_model <- function(df, X, W, subsample_size, max_depth = 4, eta = 0.3, nrounds = 100) {
  # xgboost expects 0-based integer labels
  df$y <- as.integer(factor(df$y)) - 1
  p <- ncol(X); N <- nrow(df); ratio <- subsample_size / N
  num_class <- length(unique(df$y))
  
  # TIME subset selection
  t_subset <- Sys.time()
  idx <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = W, p = p)$idx_D1
  subset_elapsed <- as.numeric(difftime(Sys.time(), t_subset, units = "secs"))
  
  dtrain <- xgb.DMatrix(
    data  = as.matrix(X[idx, , drop = FALSE]),
    label = df$y[idx]
  )
  
  # TIME training
  t_train <- Sys.time()
  mdl <- xgboost(
    data       = dtrain,
    max_depth  = max_depth,
    eta        = eta,
    nrounds    = nrounds,
    objective  = "multi:softprob",
    num_class  = num_class,
    verbose    = 0
  )
  train_elapsed <- as.numeric(difftime(Sys.time(), t_train, units = "secs"))
  
  structure(
    list(model = mdl, num_class = num_class, label_levels = sort(unique(df$y))),
    subset_time = subset_elapsed,
    train_time  = train_elapsed,
    subset_idx  = idx
  )
}

# --- Build KNN training set from WSUP subsample (subset & "build" timing) ---
fit_knn_model <- function(df, X, W, subsample_size) {
  p <- ncol(X); N <- nrow(df); ratio <- subsample_size / N
  
  # TIME subset selection
  t_subset <- Sys.time()
  idx <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = W, p = p)$idx_D1
  subset_elapsed <- as.numeric(difftime(Sys.time(), t_subset, units = "secs"))
  
  # TIME building training set object (store X[idx], y[idx])
  t_build <- Sys.time()
  out <- list(train_X = X[idx, , drop = FALSE], train_y = df$y[idx])
  build_elapsed <- as.numeric(difftime(Sys.time(), t_build, units = "secs"))
  
  structure(
    out,
    subset_time = subset_elapsed,
    train_time  = build_elapsed,  # analogous to training time
    subset_idx  = idx
  )
}

# =========================
# Runners (WSUP variants)
# =========================

# --- Run only RF models ---
run_rf_methods <- function(df, subsample_frac = 0.1, num_trees = 100, mtry = NULL) {
  feature_cols   <- setdiff(colnames(df), "y")
  X              <- as.matrix(df[, feature_cols])
  N              <- nrow(df)
  subsample_size <- floor(subsample_frac * N)
  weight_list    <- compute_weights_adaptive(df, feature_cols, subsample_size)
  
  list(
    prop_rf = fit_rf_model(df = df, X = X, W = weight_list$W_prop, subsample_size = subsample_size,
                           num_trees = num_trees, mtry = mtry),
    l2_rf   = fit_rf_model(df = df, X = X, W = weight_list$W_l2,   subsample_size = subsample_size,
                           num_trees = num_trees, mtry = mtry)
  )
}

# --- Run only XGBoost models ---
run_xgb_methods <- function(df, subsample_frac = 0.1, max_depth = 4, eta = 0.3, nrounds = 100) {
  # work on a local copy for relabeling
  df_local       <- df
  feature_cols   <- setdiff(colnames(df_local), "y")
  X              <- as.matrix(df_local[, feature_cols])
  N              <- nrow(df_local)
  subsample_size <- floor(subsample_frac * N)
  weight_list    <- compute_weights_adaptive(df_local, feature_cols, subsample_size)
  
  list(
    prop_xgb = fit_xgb_model(df = df_local, X = X, W = weight_list$W_prop, subsample_size = subsample_size,
                             max_depth = max_depth, eta = eta, nrounds = nrounds),
    l2_xgb   = fit_xgb_model(df = df_local, X = X, W = weight_list$W_l2,   subsample_size = subsample_size,
                             max_depth = max_depth, eta = eta, nrounds = nrounds)
  )
}

# --- Run only KNN models ---
run_knn_methods <- function(df, subsample_frac = 0.1) {
  feature_cols   <- setdiff(colnames(df), "y")
  X              <- as.matrix(df[, feature_cols])
  N              <- nrow(df)
  subsample_size <- floor(subsample_frac * N)
  weight_list    <- compute_weights_adaptive(df, feature_cols, subsample_size)
  
  list(
    prop_knn = fit_knn_model(df = df, X = X, W = weight_list$W_prop, subsample_size = subsample_size),
    l2_knn   = fit_knn_model(df = df, X = X, W = weight_list$W_l2,   subsample_size = subsample_size)
  )
}

# --- Optional: wrapper for all three families ---
run_all_methods <- function(df, subsample_frac = 0.1, num_trees = 100, mtry = NULL,
                            max_depth = 4, eta = 0.3, nrounds = 100) {
  c(
    run_rf_methods(df, subsample_frac = subsample_frac, num_trees = num_trees, mtry = mtry),
    run_xgb_methods(df, subsample_frac = subsample_frac, max_depth = max_depth, eta = eta, nrounds = nrounds),
    run_knn_methods(df, subsample_frac = subsample_frac)
  )
}
