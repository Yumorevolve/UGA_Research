library(ranger) # for RF
library(class)  # for K-NN
library(xgboost) # for XGBoost

source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/wsup_indices.R")

# --- Fit RF on WSP subsample ---
fit_rf_model <- function(df, X, W, subsample_size, num_trees = 100, mtry = NULL, wsp = TRUE) {
  p <- ncol(X)
  N <- nrow(df)
  ratio <- subsample_size/N
  if(wsp == TRUE){
    idx <- WSP_resampling(X, W, subsample_size) # obtain index using WSP 
  }
  else{
    idx <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = W, p = p)$idx_D1 # obtain index using sp package + weights 
  }
  df_sub <- df[idx, ]
  #w_corr <- weights(X, X[idx, ])$w
  if (is.null(mtry)) {
    mtry <- if (p >= 5) floor(p / 3) else p
  }
  # could add case.weights option = w_corr
  ranger(y ~ ., data = df_sub, num.trees = num_trees, mtry = mtry)
}

# --- Store XGBoost subsample ---
fit_xgb_model <- function(df, X, W, subsample_size, wsp = TRUE) {
  # convert to integer and ensure starts from 0
  df$y <- as.integer(factor(df$y)) - 1
  p <- ncol(X)
  N <- nrow(df)
  ratio <- subsample_size / N
  num_class <- length(unique(df$y)) 
  
  if (wsp == TRUE) {
    idx <- WSP_resampling(X, W, subsample_size)
  } else {
    idx <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = W, p = p)$idx_D1
  }
  
  dtrain <- xgb.DMatrix(
    data  = as.matrix(X[idx, ]),
    label = df$y[idx]
  )
  
  xgboost(
    data = dtrain,
    max_depth = 4,
    eta = 0.3,
    nrounds = 100,
    objective = "multi:softprob",
    num_class = num_class  
  )
}


# --- Store KNN subsample (no actual model training, so this is unweighted) ---
fit_knn_model <- function(df, X, W, subsample_size, wsp = TRUE) {
  p <- ncol(X)
  N <- nrow(df)
  ratio <- subsample_size/N
  if(wsp == TRUE){
    idx <- WSP_resampling(X, W, subsample_size)
  }else{
    idx <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = W, p = p)$idx_D1 # obtain index using sp package + weights
  }
  list(train_X = X[idx, ], train_y = df$y[idx])
}



# --- Run only RF models ---
run_rf_methods <- function(df, subsample_frac = 0.1, num_trees = 100, mtry = NULL, wsp = TRUE) {
  feature_cols <- setdiff(colnames(df), "y")
  X <- as.matrix(df[, feature_cols])
  N <- nrow(df)
  subsample_size <- floor(subsample_frac * N)
  weight_list <- compute_weights_adaptive(df, feature_cols, subsample_size)
  
  #mdl_full_rf <- ranger(y ~ ., data = df,
                        #num.trees = num_trees,
                        #mtry = ifelse(is.null(mtry), floor(sqrt(length(feature_cols))), mtry))
  list(
    #full_rf  = mdl_full_rf,
    prop_rf  = fit_rf_model(df, X, weight_list$W_prop,  subsample_size, num_trees, mtry, wsp),
    l2_rf    = fit_rf_model(df, X, weight_list$W_l2,    subsample_size, num_trees, mtry, wsp),
    sqrl2_rf = fit_rf_model(df, X, weight_list$W_sqrl2, subsample_size, num_trees, mtry, wsp),
    sqrt_rf  = fit_rf_model(df, X, weight_list$W_sqrt,  subsample_size, num_trees, mtry, wsp)
  )
}

# --- Run only XGBoost models ---
#run_xgb_methods(df, 0.1, wsp = FALSE)
run_xgb_methods <- function(df, subsample_frac = 0.1, max_depth = 4, wsp = TRUE){
  # convert to integer and ensure starts from 0
  df$y <- as.integer(factor(df$y)) - 1 
  feature_cols <- setdiff(colnames(df), "y")
  X <- as.matrix(df[, feature_cols])
  N <- nrow(df)
  subsample_size <- floor(subsample_frac * N)
  num_class <- length(unique(df$y)) 
  
  weight_list <- compute_weights_adaptive(df, feature_cols, subsample_size)
  
  # === Full data ===
  dtrain_full <- xgb.DMatrix(
    data  = X,
    label = df$y
  )
 #mdl_full_xgb <- xgboost(
    #data = dtrain_full,
    #max_depth = max_depth,
    #eta = 0.3,
    #nrounds = 100,
    #objective = "multi:softprob",
    #num_class = num_class,
    #verbose = 0
  #)
  
  # === Subsampled models ===
  list(
    #full_xgb = mdl_full_xgb,
    prop_xgb = fit_xgb_model(df, X, weight_list$W_prop, subsample_size, wsp),
    l2_xgb   = fit_xgb_model(df, X, weight_list$W_l2, subsample_size, wsp),
    sqrl2_xgb = fit_xgb_model(df, X, weight_list$W_sqrl2, subsample_size, wsp),
    sqrt_xgb  = fit_xgb_model(df, X, weight_list$W_sqrt, subsample_size, wsp)
  )
}

# --- Run only KNN models ---
run_knn_methods <- function(df, subsample_frac = 0.1, wsp = TRUE) {
  feature_cols <- setdiff(colnames(df), "y")
  X <- as.matrix(df[, feature_cols])
  N <- nrow(df)
  subsample_size <- floor(subsample_frac * N)
  weight_list <- compute_weights_adaptive(df, feature_cols, subsample_size)
  
  list(
    #full_knn  = list(train_X = X, train_y = df$y),
    prop_knn  = fit_knn_model(df, X, weight_list$W_prop,  subsample_size, wsp = wsp),
    l2_knn    = fit_knn_model(df, X, weight_list$W_l2,    subsample_size, wsp = wsp),
    sqrl2_knn = fit_knn_model(df, X, weight_list$W_sqrl2, subsample_size, wsp = wsp),
    sqrt_knn  = fit_knn_model(df, X, weight_list$W_sqrt,  subsample_size, wsp = wsp)
  )
}


# --- Optional: wrapper for all models ---
run_all_methods <- function(df, subsample_frac = 0.1, num_trees = 100, mtry = NULL, wsp = TRUE) {
  c(
    run_rf_methods(df, subsample_frac, num_trees, mtry),
    run_xgb_methods(df, subsample_frac),
    run_knn_methods(df, subsample_frac)
  )
}
