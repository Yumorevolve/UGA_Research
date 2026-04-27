# Load packages and helper functions
library(ranger)
library(caret)
library(ggplot2)
library(dplyr)
library(xgboost)
library(class)

source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulated_radial_data.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
#source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit2.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit3.R")

# Macro F1
macro_f1_score <- function(predicted, true) {
  cm <- confusionMatrix(predicted, true)
  precision <- cm$byClass[, "Precision"]
  recall <- cm$byClass[, "Recall"]
  f1 <- 2 * precision * recall / (precision + recall)
  mean(f1, na.rm = TRUE)
}

# Summary function
summarize_results <- function(results_df) {
  results_df %>%
    group_by(Method) %>%
    summarize(
      AvgSampleSize = mean(SampleSize),
      AvgTime = mean(Time, na.rm = TRUE),
      AvgF1 = mean(MacroF1, na.rm = TRUE),
      .groups = "drop"
    )
}

# Initialize results (split by size)
rf_results_10 <- data.frame(Method = character(), SampleSize = integer(), Time = numeric(), MacroF1 = numeric())
rf_results_50 <- rf_results_10
xgb_results_10 <- rf_results_10
xgb_results_50 <- rf_results_10
knn_results_10 <- rf_results_10
knn_results_50 <- rf_results_10

# Parameters
N <- 2500
n_iter <- 3
num_class <- 3

for (i in 1:n_iter) {
  cat("Running iteration", i, "...\n")
  set.seed(2025 + i)
  #data <- simulate_radial_data(N)
  data <- simulate_sparse_minority(N)
  df <- as.data.frame(data$X)
  colnames(df) <- paste0("X", seq_len(ncol(data$X)))
  df$y <- data$y
  
  #val_data <- simulate_radial_data(N/2) # This also needs to change!
  val_data <- simulate_sparse_minority(N / 2)
  val_df <- as.data.frame(val_data$X)
  colnames(val_df) <- paste0("X", seq_len(ncol(val_data$X)))
  val_df$y <- val_data$y
  
  for (wsp in c(TRUE, FALSE)) {
    wsp_label <- ifelse(wsp, "wsp", "wsup")
    
    # RF
    models_10 <- run_rf_methods(df, 0.1, 100, 2, wsp)
    models_50 <- run_rf_methods(df, 0.5, 100, 2, wsp)
    
    for (name in names(models_10)) {
      model <- models_10[[name]]
      label <- paste0(name, ", ", wsp_label)
      start_time <- Sys.time()
      preds <- predict(model, val_df)$predictions
      f1 <- macro_f1_score(factor(preds, levels = levels(factor(val_df$y))), factor(val_df$y))
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      rf_results_10 <- rbind(rf_results_10, data.frame(Method = label, SampleSize = 0.1*N, Time = elapsed, MacroF1 = f1))
    }
    for (name in names(models_50)) {
      model <- models_50[[name]]
      label <- paste0(name, ", ", wsp_label)
      start_time <- Sys.time()
      preds <- predict(model, val_df)$predictions
      f1 <- macro_f1_score(factor(preds, levels = levels(factor(val_df$y))), factor(val_df$y))
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      rf_results_50 <- rbind(rf_results_50, data.frame(Method = label, SampleSize = 0.5*N, Time = elapsed, MacroF1 = f1))
    }
    
    # XGBoost
    models_10 <- run_xgb_methods(df, 0.1, wsp = wsp)
    models_50 <- run_xgb_methods(df, 0.5, wsp = wsp)
    
    for (name in names(models_10)) {
      model <- models_10[[name]]
      label <- paste0(name, ", ", wsp_label)
      start_time <- Sys.time()
      val_X <- as.matrix(val_df[, -which(colnames(val_df) == "y")])
      preds <- predict(model, val_X)
      pred_classes <- max.col(matrix(preds, ncol = num_class, byrow = TRUE)) - 1
      f1 <- macro_f1_score(factor(pred_classes, levels = 0:(num_class - 1)), factor(val_df$y))
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      xgb_results_10 <- rbind(xgb_results_10, data.frame(Method = label, SampleSize = 0.1*N, Time = elapsed, MacroF1 = f1))
    }
    
    for (name in names(models_50)) {
      model <- models_50[[name]]
      label <- paste0(name, ", ", wsp_label)
      start_time <- Sys.time()
      val_X <- as.matrix(val_df[, -which(colnames(val_df) == "y")])
      preds <- predict(model, val_X)
      pred_classes <- max.col(matrix(preds, ncol = num_class, byrow = TRUE)) - 1
      f1 <- macro_f1_score(factor(pred_classes, levels = 0:(num_class - 1)), factor(val_df$y))
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      xgb_results_50 <- rbind(xgb_results_50, data.frame(Method = label, SampleSize = 0.5*N, Time = elapsed, MacroF1 = f1))
    }
    
    # KNN
    models_10 <- run_knn_methods(df, 0.1, wsp)
    models_50 <- run_knn_methods(df, 0.5, wsp)
    val_X <- as.matrix(val_df[, -ncol(val_df)])
    val_y <- factor(val_df$y)
    
    for (name in names(models_10)) {
      model <- models_10[[name]]
      label <- paste0(name, ", ", wsp_label)
      start_time <- Sys.time()
      preds <- knn(train = model$train_X, test = val_X, cl = model$train_y, k = 5)
      f1 <- macro_f1_score(factor(preds, levels = levels(val_y)), val_y)
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      knn_results_10 <- rbind(knn_results_10, data.frame(Method = label, SampleSize = 0.1*N, Time = elapsed, MacroF1 = f1))
    }
    
    for (name in names(models_50)) {
      model <- models_50[[name]]
      label <- paste0(name, ", ", wsp_label)
      start_time <- Sys.time()
      preds <- knn(train = model$train_X, test = val_X, cl = model$train_y, k = 5)
      f1 <- macro_f1_score(factor(preds, levels = levels(val_y)), val_y)
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      knn_results_50 <- rbind(knn_results_50, data.frame(Method = label, SampleSize = 0.5*N, Time = elapsed, MacroF1 = f1))
    }
  }
}

# Print summary tables
cat("\n=== RF Results Summary (0.1N) ===\n")
print(summarize_results(rf_results_10))
cat("\n=== RF Results Summary (0.5N) ===\n")
print(summarize_results(rf_results_50))

cat("\n=== XGBoost Results Summary (0.1N) ===\n")
print(summarize_results(xgb_results_10))
cat("\n=== XGBoost Results Summary (0.5N) ===\n")
print(summarize_results(xgb_results_50))

cat("\n=== KNN Results Summary (0.1N) ===\n")
print(summarize_results(knn_results_10))
cat("\n=== KNN Results Summary (0.5N) ===\n")
print(summarize_results(knn_results_50))


library(dplyr)
library(readr)

# === Combine all results into one long table ===
all_results <- bind_rows(
  rf_results_10  %>% mutate(Model = "RF"),
  rf_results_50  %>% mutate(Model = "RF"),
  xgb_results_10 %>% mutate(Model = "XGB"),
  xgb_results_50 %>% mutate(Model = "XGB"),
  knn_results_10 %>% mutate(Model = "KNN"),
  knn_results_50 %>% mutate(Model = "KNN")
) %>%
  select(Model, Method, SampleSize, Time, MacroF1)

# Save the full, combined run-level table
write_csv(all_results, "all_results_runs.csv")

# === (Optional) One combined summary table ===
combined_summary <- all_results %>%
  group_by(Model, Method, SampleSize) %>%
  summarize(
    AvgTime  = mean(Time, na.rm = TRUE),
    AvgF1    = mean(MacroF1, na.rm = TRUE),
    .groups  = "drop"
  ) %>%
  arrange(Model, SampleSize, Method)

write_csv(combined_summary, "all_results_summary.csv")

