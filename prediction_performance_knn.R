# Run for KNN only 
# Prediction output class labels
library(ranger)
library(caret)
library(ggplot2)
library(dplyr)
library(class) # for KNN
library(ranger) # for RF


# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulated_radial_data.R")
#source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit2.R")


# Define metric functions:
macro_f1_score <- function(predicted, true) {
  cm <- confusionMatrix(predicted, true)
  precision <- cm$byClass[, "Precision"]
  recall <- cm$byClass[, "Recall"]
  f1 <- 2 * precision * recall / (precision + recall)
  mean(f1, na.rm = TRUE)
}

# Compute weighted f1 score (weighted by Nc/N, class proportion): 
weighted_f1_score <- function(predicted, true, Nk_vec) {
  true <- factor(true)
  predicted <- factor(predicted, levels = levels(true))
  
  cm <- confusionMatrix(predicted, true)
  precision <- cm$byClass[, "Precision"]
  recall <- cm$byClass[, "Recall"]
  f1 <- 2 * precision * recall / (precision + recall)
  f1[is.nan(f1)] <- 0
  
  # Fix: remove "Class: " prefix to match Nk_vec names
  class_labels <- gsub("Class: ", "", rownames(cm$byClass))
  weights <- Nk_vec[class_labels] / sum(Nk_vec)
  weights[is.na(weights)] <- 0
  
  weighted_f1 <- sum(weights * f1)
  return(weighted_f1)
}


N <- 2500
KNN_results_macro <- data.frame(Iteration = integer(), Method = character(), F1 = numeric())
KNN_results_wt <- data.frame(Iteration = integer(), Method = character(), F1 = numeric())

for (i in 1:50) {
  cat("Running KNN iteration", i, "...\n")
  set.seed(2025 + i)
  
  # Simulate full training data
  train_data <- simulate_radial_data(N)
  train_df <- as.data.frame(train_data$X)
  colnames(train_df) <- paste0("X", seq_len(ncol(train_data$X)))
  train_df$y <- train_data$y
  
  # Fit KNN models (store subsamples only)
  models_10 <- run_knn_methods(train_df, subsample_frac = 0.1)
  models_50 <- run_knn_methods(train_df, subsample_frac = 0.5)
  
  # Simulate validation data
  val_data <- simulate_radial_data(as.integer(0.5 * N))
  val_X <- as.matrix(val_data$X)
  val_y <- factor(val_data$y)
  Nk_vec <- table(val_y)  # true class sizes
  
  
  # Store macro F1
  KNN_results_macro <- rbind(
    KNN_results_macro,
    data.frame(Iteration = i, Method = "Full", F1 = macro_f1_score(knn(models_10$full_knn$train_X, val_X, models_10$full_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub10% (Proportional)", F1 = macro_f1_score(knn(models_10$prop_knn$train_X, val_X, models_10$prop_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub10% (L2 norm)", F1 = macro_f1_score(knn(models_10$l2_knn$train_X, val_X, models_10$l2_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub10% (SqrL2 norm)", F1 = macro_f1_score(knn(models_10$sqrl2_knn$train_X, val_X, models_10$sqrl2_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub10% (Sqrt)", F1 = macro_f1_score(knn(models_10$sqrt_knn$train_X, val_X, models_10$sqrt_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub50% (Proportional)", F1 = macro_f1_score(knn(models_50$prop_knn$train_X, val_X, models_50$prop_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub50% (L2 norm)", F1 = macro_f1_score(knn(models_50$l2_knn$train_X, val_X, models_50$l2_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub50% (SqrL2 norm)", F1 = macro_f1_score(knn(models_50$sqrl2_knn$train_X, val_X, models_50$sqrl2_knn$train_y, k = 5), val_y)),
    data.frame(Iteration = i, Method = "Sub50% (Sqrt)", F1 = macro_f1_score(knn(models_50$sqrt_knn$train_X, val_X, models_50$sqrt_knn$train_y, k = 5), val_y))
  )
}

# Plot results: 
KNN_results_macro$Method <- factor(KNN_results_macro$Method, levels = c(
  "Full",
  "Sub10% (Proportional)",
  "Sub10% (L2 norm)",
  "Sub10% (SqrL2 norm)",
  "Sub10% (Sqrt)",
  "Sub50% (Proportional)",
  "Sub50% (L2 norm)",
  "Sub50% (SqrL2 norm)",
  "Sub50% (Sqrt)"
))

KNN_results_wt$Method <- factor(KNN_results_wt$Method, levels = levels(KNN_results_macro$Method))

# --- Macro F1 ---
mean_df_knn_macro <- KNN_results_macro %>%
  group_by(Method) %>%
  summarise(mean_f1 = mean(F1), .groups = "drop")

y_max_knn_macro <- max(KNN_results_macro$F1)

ggplot(KNN_results_macro, aes(x = Method, y = F1, fill = Method)) +
  geom_boxplot(width = 0.5, outlier.shape = 21, alpha = 0.8) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray40", linewidth = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 8, size = 3, color = "black", alpha = 0.6) +
  geom_text(
    data = mean_df_knn_macro,
    aes(x = Method, y = y_max_knn_macro + 0.015, label = sprintf("%.3f", mean_f1)),
    inherit.aes = FALSE,
    size = 3.5
  ) +
  ylab("Macro F1 Score") +
  ggtitle("Prediction Performance (50 Simulations) - KNN") +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 25, hjust = 1),
    plot.title = element_text(hjust = 0.5)
  )

# --- Weighted F1 ---
mean_df_knn_wt <- KNN_results_wt %>%
  group_by(Method) %>%
  summarise(mean_f1 = mean(F1, na.rm = TRUE), .groups = "drop")

y_max_knn_wt <- max(KNN_results_wt$F1)

ggplot(KNN_results_wt, aes(x = Method, y = F1, fill = Method)) +
  geom_boxplot(width = 0.5, outlier.shape = 21, alpha = 0.8) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray40", linewidth = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 8, size = 3, color = "black", alpha = 0.6) +
  geom_text(
    data = mean_df_knn_wt,
    aes(x = Method, y = 0.998, label = sprintf("%.3f", mean_f1)),
    inherit.aes = FALSE,
    size = 3.5
  )+
  ylab("Weighted F1 Score") +
  ggtitle("Weighted F1 (50 Simulations) - KNN") +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 25, hjust = 1),
    plot.title = element_text(hjust = 0.5)
  )

