# Prediction performance on new simulated data: 

## Sparse Minority: 

## Prediction performance - F1 score
# update on l1 norm @ 5/22/2025
# This code includes sampling using three different methods (l1 & l2 norm & sqrt)

library(ranger)
library(caret)
library(ggplot2)
library(proxy)  # for Manhattan distance matrix
library(dplyr)

# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_opt.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit.R")


# clarify what is meant by 'positive' 
# Compute macro f1 score: 
macro_f1_score <- function(predicted, true) {
  cm <- confusionMatrix(predicted, true)
  precision <- cm$byClass[, "Precision"]
  recall <- cm$byClass[, "Recall"]
  f1 <- 2 * precision * recall / (precision + recall)
  mean(f1, na.rm = TRUE)
}

N <- 2500
results <- data.frame(Method = character(), F1 = numeric())

for (i in 1:50) {
  cat("Running iteration", i, "...\n")
  set.seed(2025 + i)
  
  # Simulate data:
  data <- simulate_sparse_minority(N)
  df <- as.data.frame(data$X)
  colnames(df) <- paste0("X", seq_len(ncol(data$X)))
  df$y <- data$y
  feature_cols <- setdiff(colnames(df), "y")
  #compute_weights_opt(df, feature_cols)
  # Fit models on training data with 2 sizes:
  # run_all_methods is defined in model_fit function
  models_10 <- run_all_methods(df, subsample_frac = 0.1, num_trees = 100, mtry = 2)
  models_50 <- run_all_methods(df, subsample_frac = 0.5, num_trees = 100, mtry = 2)
  
  # Simulate validation data
  val_data <- simulate_sparse_minority(0.5 * N)
  val_df <- as.data.frame(val_data$X)
  colnames(val_df) <- paste0("X", seq_len(ncol(val_data$X)))
  val_df$y <- val_data$y
  
  # F1 scores
  results <- rbind(
    results,
    data.frame(Method = "Full", F1 = macro_f1_score(predict(models_10$full, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Proportional)", F1 = macro_f1_score(predict(models_10$prop, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (L1 norm)", F1 = macro_f1_score(predict(models_10$l1, val_df)$predictions, val_df$y)),
    #data.frame(Method = "Sub10% (L2 norm)", F1 = macro_f1_score(predict(models_10$l2, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Sqrt)", F1 = macro_f1_score(predict(models_10$sqrt, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Proportional)", F1 = macro_f1_score(predict(models_50$prop, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (L1 norm)", F1 = macro_f1_score(predict(models_50$l1, val_df)$predictions, val_df$y)),
    #data.frame(Method = "Sub50% (L2 norm)", F1 = macro_f1_score(predict(models_50$l2, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Sqrt)", F1 = macro_f1_score(predict(models_50$sqrt, val_df)$predictions, val_df$y))
  )
}

# --- Plot results ---

# Based on method level:
results$Method <- factor(results$Method, levels = c(
  "Full",
  "Sub10% (Proportional)",
  "Sub10% (L1 norm)",
  "Sub10% (Sqrt)",
  "Sub50% (Proportional)",
  "Sub50% (L1 norm)",
  "Sub50% (Sqrt)"
))

mean_df <- results %>%
  group_by(Method) %>%
  summarise(mean_f1 = mean(F1), .groups = "drop")

y_max <- max(results$F1)

ggplot(results, aes(x = Method, y = F1, fill = Method)) +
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
  ggtitle("Prediction Performance (50 Simulations) Sparse Minority") +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 25, hjust = 1),
    plot.title = element_text(hjust = 0.5)
  )