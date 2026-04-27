# =========================
# Load packages & helpers
# =========================
library(ranger)   # RF
library(caret)    # confusionMatrix
library(ggplot2)
library(dplyr)
library(xgboost)  # XGBoost
library(class)    # KNN
library(readr)

# --- Your sources ---
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulated_radial_data.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
# model_fit3.R should define fit_* & run_* and attach attrs: subset_time, train_time, subset_idx
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit3.R")

# =========================
# Metrics & summary helpers
# =========================
macro_f1_score <- function(predicted, true) {
  # ensure same levels
  true <- factor(true)
  predicted <- factor(predicted, levels = levels(true))
  cm <- confusionMatrix(predicted, true)
  precision <- cm$byClass[, "Precision"]
  recall    <- cm$byClass[, "Recall"]
  f1        <- 2 * precision * recall / (precision + recall)
  mean(f1, na.rm = TRUE)
}

# =========================
# Parameters
# =========================
N            <- 2500
n_iter       <- 30
subset_props <- seq(0.1, 0.9, by = 0.1)

# =========================
# Result containers (unified)
# =========================
rf_results_all  <- data.frame()
xgb_results_all <- data.frame()
knn_results_all <- data.frame()

set.seed(2025)  # global reproducibility

# =========================
# Main experiment loop
# =========================
for (prop in subset_props) {
  for (i in 1:n_iter) {
    cat(sprintf("Running prop=%.1f, iter=%d ...\n", prop, i))
    seed_i <- 2025 + i
    set.seed(seed_i)
    
    # --- Training data (choose one) ---
    #data <- simulate_radial_data(N)
    data <- simulate_sparse_minority(N)
    
    df <- as.data.frame(data$X)
    colnames(df) <- paste0("X", seq_len(ncol(data$X)))
    df$y <- as.factor(data$y)
    
    # --- Validation data ---
    #val_data <- simulate_radial_data(N / 2)
    val_data <- simulate_sparse_minority(N / 2)
    val_df <- as.data.frame(val_data$X)
    colnames(val_df) <- paste0("X", seq_len(ncol(val_data$X)))
    val_df$y <- as.factor(val_data$y)
    
    # ========= RF (WSUP) =========
    rf_models <- run_rf_methods(df, subsample_frac = prop, num_trees = 100, mtry = NULL)
    for (name in names(rf_models)) {
      mdl <- rf_models[[name]]
      
      subset_time <- attr(mdl, "subset_time")
      train_time  <- attr(mdl, "train_time")
      
      preds <- predict(mdl$model, val_df)$predictions
      f1 <- macro_f1_score(factor(preds, levels = levels(factor(val_df$y))), factor(val_df$y))
      
      rf_results_all <- rbind(
        rf_results_all,
        data.frame(
          Model="RF", Method=name, SampleSize=as.integer(prop * N),
          SubsetTime=subset_time, TrainTime=train_time,
          TotalTime=subset_time + train_time, MacroF1=f1,
          Iter=i
        )
      )
    }
    
    # ========= XGB (WSUP) =========
    df_xgb <- df
    xgb_models <- run_xgb_methods(df_xgb, subsample_frac = prop, max_depth = 4)
    
    for (name in names(xgb_models)) {
      mdl <- xgb_models[[name]]
      
      subset_time <- attr(mdl, "subset_time")
      train_time  <- attr(mdl, "train_time")
      
      val_X <- as.matrix(val_df[, -which(colnames(val_df) == "y")])
      preds <- predict(mdl$model, val_X)
      pred_classes <- max.col(matrix(preds, ncol = num_class, byrow = TRUE)) - 1
      f1 <- macro_f1_score(factor(pred_classes, levels = 0:(num_class - 1)), factor(val_df$y))
      
      xgb_results_all <- rbind(
        xgb_results_all,
        data.frame(
          Model="XGB", Method=name, SampleSize=as.integer(prop * N),
          SubsetTime=subset_time, TrainTime=train_time,
          TotalTime=subset_time + train_time, MacroF1=f1,
          Iter=i
        )
      )
    }
    
    # ========= KNN (WSUP) =========
    knn_models <- run_knn_methods(df, subsample_frac = prop)
    val_X <- as.matrix(val_df[, -ncol(val_df)])
    val_y <- factor(val_df$y)
    
    for (name in names(knn_models)) {
      mdl <- knn_models[[name]]
      
      subset_time <- attr(mdl, "subset_time")
      train_time  <- attr(mdl, "train_time")  # "build" time
      
      preds <- knn(train = mdl$train_X, test = val_X, cl = mdl$train_y, k = 5)
      f1 <- macro_f1_score(factor(preds, levels = levels(val_y)), val_y)
      
      knn_results_all <- rbind(
        knn_results_all,
        data.frame(
          Model="KNN", Method=name, SampleSize=as.integer(prop * N),
          SubsetTime=subset_time, TrainTime=train_time,
          TotalTime=subset_time + train_time, MacroF1=f1,
          Iter=i
        )
      )
    }
  }
}

# =========================
# Combine & save (all sizes)
# =========================
all_results <- bind_rows(rf_results_all, xgb_results_all, knn_results_all) %>%
  mutate(SampleProp = SampleSize / N)

#write_csv(all_results, "wsup_all_results_runs.csv")

combined_summary <- all_results %>%
  group_by(Model, Method, SampleSize) %>%
  summarize(
    AvgSubsetTime = mean(SubsetTime, na.rm = TRUE),
    AvgTrainTime  = mean(TrainTime,  na.rm = TRUE),
    AvgTotalTime  = mean(TotalTime,  na.rm = TRUE),
    AvgF1         = mean(MacroF1,    na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(Model, SampleSize, Method)

write_csv(combined_summary, "/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/sparse_wsup_all_results_summary.csv")

cat("\n=== Combined Summary (saved to wsup_all_results_summary.csv) ===\n")
print(combined_summary)

