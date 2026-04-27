# Prediction performance on simulated data
## This involve using original simulated data and the sparse minority simulated data: 

## Prediction performance - F1 score
# This code includes sampling using three different methods (l2 & squarel2 norm & sqrt)

library(ranger)
library(caret)
library(ggplot2)
library(proxy)  # for Manhattan distance matrix
library(dplyr)
library(ranger) # for RF


# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulated_radial_data.R")
#source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit2.R")


# clarify what is meant by 'positive' 
# Compute macro f1 score: 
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
RF_results_macro <- data.frame(Method = character(), F1 = numeric())
RF_results_wt <- data.frame(Method = character(), F1 = numeric())

for (i in 1:50) {
  cat("Running iteration", i, "...\n")
  set.seed(2025 + i)
  
  # Simulate data: 
  # Change setting as needed
  data <- simulate_radial_data(N)
  df <- as.data.frame(data$X)
  colnames(df) <- paste0("X", seq_len(ncol(data$X)))
  df$y <- data$y
  feature_cols <- setdiff(colnames(df), "y")
  
  # Fit models on training data with 2 sizes:
  # run_all_methods is defined in model_fit function
  models_10 <- run_all_methods(df, subsample_frac = 0.1, num_trees = 100, mtry = 2)
  models_50 <- run_all_methods(df, subsample_frac = 0.5, num_trees = 100, mtry = 2)
  
  # Simulate validation data
  val_data <- simulate_radial_data(0.5 * N)
  val_df <- as.data.frame(val_data$X)
  colnames(val_df) <- paste0("X", seq_len(ncol(val_data$X)))
  val_df$y <- val_data$y
  
  # Macro F1 scores
  RF_results_macro <- rbind(
    RF_results_macro,
    data.frame(Method = "Full", F1 = macro_f1_score(predict(models_10$full_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Proportional)", F1 = macro_f1_score(predict(models_10$prop_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (L2 norm)", F1 = macro_f1_score(predict(models_10$l2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (SqrL2 norm)", F1 = macro_f1_score(predict(models_10$sqrl2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Sqrt)", F1 = macro_f1_score(predict(models_10$sqrt_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Proportional)", F1 = macro_f1_score(predict(models_50$prop_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (L2 norm)", F1 = macro_f1_score(predict(models_50$l2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (SqrL2 norm)", F1 = macro_f1_score(predict(models_50$sqrl2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Sqrt)", F1 = macro_f1_score(predict(models_50$sqrt_rf, val_df)$predictions, val_df$y))
  )

  # Weighted F1 scores
  RF_results_wt <- rbind(
    RF_results_wt,
    data.frame(Method = "Full", F1 = weighted_f1_score(predict(models_10$full_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Proportional)", F1 = weighted_f1_score(predict(models_10$prop_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (L2 norm)", F1 = weighted_f1_score(predict(models_10$l2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (SqrL2 norm)", F1 = weighted_f1_score(predict(models_10$sqrl2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Sqrt)", F1 = weighted_f1_score(predict(models_10$sqrt_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Proportional)", F1 = weighted_f1_score(predict(models_50$prop_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (L2 norm)", F1 = weighted_f1_score(predict(models_50$l2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (SqrL2 norm)", F1 = weighted_f1_score(predict(models_50$sqrl2_rf, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Sqrt)", F1 = weighted_f1_score(predict(models_50$sqrt_rf, val_df)$predictions, val_df$y))
  )
}

# --- Plot results ---

# ---- Macro F1 score ----:
RF_results_macro$Method <- factor(RF_results_macro$Method, levels = c(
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

mean_df <- RF_results_macro %>%
  group_by(Method) %>%
  summarise(mean_f1 = mean(F1), .groups = "drop")

y_max <- max(RF_results_macro$F1)

ggplot(RF_results_macro, aes(x = Method, y = F1, fill = Method)) +
  geom_boxplot(width = 0.5, outlier.shape = 21, alpha = 0.8) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray40", linewidth = 0.6) +
  # Add mean values:
  stat_summary(fun = mean, geom = "point", shape = 8, size = 3, color = "black", alpha = 0.6) +
  geom_text(
    data = mean_df,
    aes(x = Method, y = y_max + 0.015, label = sprintf("%.3f", mean_f1)),
    inherit.aes = FALSE,
    size = 3.5
  ) +
  
  ylab("Macro F1 Score") +
  ggtitle("Prediction Performance (50 Simulations) Original Simulated") +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 25, hjust = 1),
    plot.title = element_text(hjust = 0.5)
  )

#--- Weighted F1 score ----:
RF_results_wt$Method <- factor(RF_results_wt$Method, levels = c(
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

mean_df_rf_wt <- RF_results_wt %>%
  group_by(Method) %>%
  summarise(mean_f1 = mean(F1), .groups = "drop")

y_max_rf_wt <- max(RF_results_wt$F1)

ggplot(RF_results_wt, aes(x = Method, y = F1, fill = Method)) +
  geom_boxplot(width = 0.5, outlier.shape = 21, alpha = 0.8) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray40", linewidth = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 8, size = 3, color = "black", alpha = 0.6) +
  geom_text(
    data = mean_df_rf_wt,
    aes(x = Method, y = y_max_rf_wt + 0.015, label = sprintf("%.3f", mean_f1)),
    inherit.aes = FALSE,
    size = 3.5
  ) +
  ylab("Weighted F1 Score") +
  ggtitle("Weighted F1 (50 Simulations) - Random Forest") +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 25, hjust = 1),
    plot.title = element_text(hjust = 0.5)
  )

