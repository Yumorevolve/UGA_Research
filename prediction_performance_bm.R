# Prediction performance on bm latent data:


library(ranger)
library(caret)
library(ggplot2)
library(proxy)  # for Manhattan distance matrix

# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_unique_05012025.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_wsp.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_bm_latent_data.R")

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
  data <- simulate_bm_latent_data(N)
  df <- as.data.frame(data$X)
  colnames(df) <- paste0("X", seq_len(ncol(data$X)))
  df$y <- data$y
  feature_cols <- setdiff(colnames(df), "y")
  
  # Fit models on training data with 2 sizes:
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
    data.frame(Method = "Sub10% (L1 norm)", F1 = macro_f1_score(predict(models_10$l1, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (L2 norm)", F1 = macro_f1_score(predict(models_10$l2, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub10% (Sqrt)", F1 = macro_f1_score(predict(models_10$sqrt, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (L1 norm)", F1 = macro_f1_score(predict(models_50$l1, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (L2 norm)", F1 = macro_f1_score(predict(models_50$l2, val_df)$predictions, val_df$y)),
    data.frame(Method = "Sub50% (Sqrt)", F1 = macro_f1_score(predict(models_50$sqrt, val_df)$predictions, val_df$y))
  )
}

# --- Plot results ---
ggplot(results, aes(x = Method, y = F1, fill = Method)) +
  geom_boxplot(width = 0.5) +
  ylab("Macro F1 Score") +
  ggtitle("Prediction Performance (50 Simulations) bm latent") +
  theme_minimal() +
  theme(legend.position = "none")
