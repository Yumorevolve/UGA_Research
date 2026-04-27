## WSP sampling + model fit
library(ranger) # for RF
library(class) # for K-NN
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")

# This model fit function run below model choices: 
# Random   

# K-NN 

# --- Fit ranger (RF) model on WSP subsample ---
fit_rf_model <- function(df, X, W, subsample_size, num_trees = 100, mtry = NULL) {
  idx <- WSP_resampling(X, W, subsample_size)
  df_sub <- df[idx, ]
  w_corr <- weights(X, X[idx, ])$w # The correct weights function generate for both weights and energy distance
  
  # mtry: denotes the number of features used for each split in a tree
  # The assigned rule depending on number of features, this is same as model free paper's setting
  p <- ncol(X) # number of features
  if (is.null(mtry)) {
    mtry <- if (p >= 5) floor(p / 3) else p
  }
  
  mdl <- ranger(y ~ ., data = df_sub, num.trees = num_trees, mtry = mtry, case.weights = w_corr)
  return(mdl)
}

# --- Store KNN subsample (no actual training phase) ---
fit_knn_model <- function(df, X, W, subsample_size) {
  idx <- WSP_resampling(X, W, subsample_size)
  list(train_X = X[idx, ], train_y = df$y[idx])
}

# --- Run all models for all resampling methods (with different sample weights) ---
run_all_methods <- function(df, subsample_frac = 0.1, num_trees = 100, mtry = NULL) {
  feature_cols <- setdiff(colnames(df), "y")
  X <- as.matrix(df[, feature_cols])
  N <- nrow(df)
  subsample_size <- floor(subsample_frac * N)
  
  weight_list <- compute_weights_adaptive(df, feature_cols = feature_cols, n_total = subsample_size)
  
  # Full RF model 
  mdl_full_rf <- ranger(y ~ ., data = df, num.trees = num_trees, mtry = ifelse(is.null(mtry), floor(sqrt(length(feature_cols))), mtry))
  
  # Full K-NN model
  mdl_full_knn <- list(train_X = X, train_y = y)
  
  # WSP-subsampled RF models
  mdl_sqrl2_rf <- fit_rf_model(df, X, weight_list$W_sqrl2, subsample_size, num_trees, mtry)
  mdl_l2_rf    <- fit_rf_model(df, X, weight_list$W_l2,   subsample_size, num_trees, mtry)
  mdl_sqrt_rf  <- fit_rf_model(df, X, weight_list$W_sqrt, subsample_size, num_trees, mtry)
  mdl_prop_rf  <- fit_rf_model(df, X, weight_list$W_prop, subsample_size, num_trees, mtry)
  
  
  # WSP-subsampled KNN models
  mdl_sqrl2_knn <- fit_knn_model(df, X, weight_list$W_sqrl2, subsample_size)
  mdl_l2_knn    <- fit_knn_model(df, X, weight_list$W_l2,   subsample_size)
  mdl_sqrt_knn  <- fit_knn_model(df, X, weight_list$W_sqrt, subsample_size)
  mdl_prop_knn  <- fit_knn_model(df, X, weight_list$W_prop, subsample_size)
  
  return(list(
    # Full models
    full_rf = mdl_full_rf,
    full_knn = mdl_full_knn,
    
    # RF models
    sqrl2_rf = mdl_sqrl2_rf,
    l2_rf = mdl_l2_rf,
    sqrt_rf = mdl_sqrt_rf,
    prop_rf = mdl_prop_rf,
    
    # KNN
    sqrl2_knn = mdl_sqrl2_knn,
    l2_knn    = mdl_l2_knn,
    sqrt_knn  = mdl_sqrt_knn,
    prop_knn  = mdl_prop_knn
  ))
}
