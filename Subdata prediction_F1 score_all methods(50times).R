## Prediction performance - F1 score
# update on l1 norm @ 5/22/2025
# This code includes sampling using three different methods (l1 & l2 norm & sqrt)

library(ranger)
library(caret)
library(ggplot2)
library(proxy)  # for Manhattan distance matrix

# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_unique_05012025.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")

simulate_radial_data <- function(N) {
  X <- matrix(rnorm(N * 2), ncol = 2)
  r <- sqrt(rowSums(X^2))
  # Current labeling is not 'ordered'
  y <- rep(0, N)
  y[r > quantile(r, 0.95)] <- 1 # First minority class (Class 1)
  y[r < quantile(r, 0.03)] <- 2 # Second minority class (Class 2)
  y <- as.factor(y)
  return(list(X = X, y = y))
}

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
  cat("Running iteration", i, "...\n")  # Progress counter
  set.seed(2025 + i)
  data <- simulate_radial_data(N)
  df <- data.frame(X1 = data$X[, 1], X2 = data$X[, 2], y = data$y)
  X <- as.matrix(df[, c("X1", "X2")])
  
  N1 <- sum(df$y == 0) # Majority class
  N2 <- sum(df$y == 1) # 125, First minority class
  N3 <- sum(df$y == 2) # 75, Second minority class
  df_class0 <- df[df$y == 0, c("X1", "X2")] # filter features for class j
  df_class1 <- df[df$y == 1, c("X1", "X2")]
  df_class2 <- df[df$y == 2, c("X1", "X2")]
  dist_matrix0 <- as.matrix(dist(df_class0, method = "manhattan"))
  dist_matrix1 <- as.matrix(dist(df_class1, method = "manhattan"))
  dist_matrix2 <- as.matrix(dist(df_class2, method = "manhattan"))
  # feature-wise l2 variance estimate 
  sigma1 <- sqrt(mean(diag(var(df[df$y == 0, 1:2])))) # this is computing sqrt of mean trace of the sample covariance matrix of class 0 (fomula is a bit different from below)
  sigma2 <- sqrt(mean(diag(var(df[df$y == 1, 1:2]))))
  sigma3 <- sqrt(mean(diag(var(df[df$y == 2, 1:2]))))
  
  # feature-wise l1 variance estimate (notice the Nj is divided outside sqrt)
  sigma1_l1 <- sqrt(sum(dist_matrix0))/N1
  sigma2_l1 <- sqrt(sum(dist_matrix1))/N2
  sigma3_l1 <- sqrt(sum(dist_matrix2))/N3
  
  # weights formula based on l1 norm & BM assumption: 
  w1_l1 <- (sqrt(N1) * sigma1_l1)/(sqrt(N1) * sigma1_l1 + sqrt(N2) * sigma2_l1 + sqrt(N3) * sigma3_l1) # 0.7090343
  w2_l1 <- (sqrt(N2) * sigma2_l1)/(sqrt(N1) * sigma1_l1 + sqrt(N2) * sigma2_l1 + sqrt(N3) * sigma3_l1) # 0.2451263
  w3_l1 <- (sqrt(N3) * sigma3_l1)/(sqrt(N1) * sigma1_l1 + sqrt(N2) * sigma2_l1 + sqrt(N3) * sigma3_l1) # 0.0458394
  
  # weights formula based on l2 norm & Neyman allocation: 
  w1 <- (sqrt(N1) * sigma1)/(sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3) # 0.6616258
  w2 <- (sqrt(N2) * sigma2)/(sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3) # 0.3235793
  w3 <- (sqrt(N3) * sigma3)/(sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3) # 0.0146941
  
  # sqrt allocation's weights: 
  w1_l1_try <- (sigma1_l1)/(sigma1_l1 + sigma2_l1 + sigma3_l1)
  tilde_w1 <- sqrt(N1)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.7073612
  tilde_w2 <- sqrt(N2)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.1649044
  tilde_w3 <- sqrt(N3)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.1277344
  
  # Assigning weights to each observation: 
  W_l1 <- c(ifelse(df$y == 0, w1_l1/N1, ifelse(df$y == 1, w2_l1/N2, w3_l1/N3)))
  W <- c(ifelse(df$y == 0, w1/N1, ifelse(df$y == 1, w2/N2, w3/N3))) # wi = wi/Ni normalized weights, weights input for WSP, M-dimensional vector
  tilde_W <- c(ifelse(df$y == 0, tilde_w1/N1, ifelse(df$y == 1, tilde_w2/N2, tilde_w3/N3))) 
  
  # full model:
  mdl_full <- ranger(y ~ ., data = df, num.trees = 100, mtry = 2) # full data
  
  #---- subdata 1-----#
  # l1 norm: 
  idx1_l1 <- WSP_resampling_unique(X, W_l1, floor(0.1 * N)) 
  df1_l1 <- df[idx1_l1, ]
  w1_corr_l1 <- weights(X, X[idx1_l1, ])$w
  mdl_sub1_l1 <- ranger(y ~ ., data = df1_l1, num.trees = 100, mtry = 2, case.weights = w1_corr_l1)
  # l2 norm:
  idx1 <- WSP_resampling_unique(X, W, floor(0.1 * N)) 
  df1 <- df[idx1, ]
  w1_corr <- weights(X, X[idx1, ])$w
  mdl_sub1 <- ranger(y ~ ., data = df1, num.trees = 100, mtry = 2, case.weights = w1_corr)
  # sqrt:
  idx11 <- WSP_resampling_unique(X, tilde_W, floor(0.1 * N))
  df11 <- df[idx11, ]
  tilde_w1_corr <- weights(X, X[idx11, ])$w
  mdl_sub11 <- ranger(y ~ ., data = df11, num.trees = 100, mtry = 2, case.weights = tilde_w1_corr)
  
  #---- subdata 2-----#
  # l1 norm: 
  idx2_l1 <- WSP_resampling_unique(X, W_l1, floor(0.5 * N)) 
  df2_l1 <- df[idx2_l1, ]
  w2_corr_l1 <- weights(X, X[idx2_l1, ])$w
  mdl_sub2_l1 <- ranger(y ~ ., data = df2_l1, num.trees = 100, mtry = 2, case.weights = w2_corr_l1)
  # l2 norm:
  idx2 <- WSP_resampling_unique(X, W, floor(0.5 * N)) 
  df2 <- df[idx2, ]
  w2_corr <- weights(X, X[idx2, ])$w
  mdl_sub2 <- ranger(y ~ ., data = df2, num.trees = 100, mtry = 2, case.weights = w2_corr)
  # sqrt: 
  idx22 <- WSP_resampling_unique(X, tilde_W, floor(0.5 * N))
  df22 <- df[idx22, ]
  tilde_w2_corr <- weights(X, X[idx22, ])$w
  mdl_sub22 <- ranger(y ~ ., data = df22, num.trees = 100, mtry = 2, case.weights = tilde_w2_corr)
  
  val <- simulate_radial_data(0.5*N)
  val_df <- data.frame(X1 = val$X[, 1], X2 = val$X[, 2], y = val$y)
  
  f1_full <- macro_f1_score(predict(mdl_full, val_df)$predictions, val_df$y)
  # l1 norm:
  f1_sub1_l1 <- macro_f1_score(predict(mdl_sub1_l1, val_df)$predictions, val_df$y)
  f1_sub2_l1 <- macro_f1_score(predict(mdl_sub2_l1, val_df)$predictions, val_df$y)
  # l2 norm:
  f1_sub1 <- macro_f1_score(predict(mdl_sub1, val_df)$predictions, val_df$y)
  f1_sub2 <- macro_f1_score(predict(mdl_sub2, val_df)$predictions, val_df$y)
  # sqrt:
  f1_sub11 <- macro_f1_score(predict(mdl_sub11, val_df)$predictions, val_df$y)
  f1_sub22 <- macro_f1_score(predict(mdl_sub22, val_df)$predictions, val_df$y)
  
  results <- rbind(
    results,
    data.frame(Method = "Full", F1 = f1_full),
    data.frame(Method = "Sub10% (L1norm)", F1 = f1_sub1_l1),
    data.frame(Method = "Sub50% (L1 norm)", F1 = f1_sub2_l1),
    data.frame(Method = "Sub10% (L2 norm)", F1 = f1_sub1),
    data.frame(Method = "Sub50% (L2 norm)", F1 = f1_sub2),
    data.frame(Method = "Sub10% (Sqrt)", F1 = f1_sub11),
    data.frame(Method = "Sub50% (Sqrt)", F1 = f1_sub22)
  )
}

# Plot
ggplot(results, aes(x = Method, y = F1, fill = Method)) +
  geom_boxplot(width = 0.5) +
  ylab("Macro F1 Score") +
  ggtitle("Prediction Performance (50 Simulations)") +
  theme_minimal() +
  theme(legend.position = "none")
