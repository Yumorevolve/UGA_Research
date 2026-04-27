## Prediction performance - Accuracy

library(ranger)
library(caret)
library(ggplot2)

# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_unique_05012025.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")

simulate_radial_data <- function(N) {
  X <- matrix(rnorm(N * 2), ncol = 2)
  r <- sqrt(rowSums(X^2))
  y <- rep(0, N)
  y[r > quantile(r, 0.95)] <- 1
  y[r < quantile(r, 0.03)] <- 2
  y <- as.factor(y)
  return(list(X = X, y = y))
}

N <- 2500
results <- data.frame(Method = character(), Accuracy = numeric())

for (i in 1:50) {
  cat("Running iteration", i, "...\n")
  set.seed(2025 + i)
  
  data <- simulate_radial_data(N)
  df <- data.frame(X1 = data$X[, 1], X2 = data$X[, 2], y = data$y)
  X <- as.matrix(df[, c("X1", "X2")])
  
  N1 <- sum(df$y == 0)
  N2 <- sum(df$y == 1)
  N3 <- sum(df$y == 2)
  sigma1 <- sqrt(mean(diag(var(df[df$y == 0, 1:2])))) # this is computing sqrt of mean trace of the sample covariance matrix of class 0
  sigma2 <- sqrt(mean(diag(var(df[df$y == 1, 1:2]))))
  sigma3 <- sqrt(mean(diag(var(df[df$y == 2, 1:2]))))
  
  w1 <- (sqrt(N1) * sigma1)/(sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3)
  w2 <- (sqrt(N2) * sigma2)/(sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3)
  w3 <- (sqrt(N3) * sigma3)/(sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3)
  W <- ifelse(df$y == 0, w1/N1, ifelse(df$y == 1, w2/N2, w3/N3))
  # Neyman Allocation's weights: 
  tilde_w1 <- sqrt(N1)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) 
  tilde_w2 <- sqrt(N2)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) 
  tilde_w3 <- sqrt(N3)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) 
  
  # Assigning weights to each observation: 
  W <- c(ifelse(df$y == 0, w1/N1, ifelse(df$y == 1, w2/N2, w3/N3))) # wi = wi/Ni normalized weights, weights input for WSP, M-dimensional vector
  tilde_W <- c(ifelse(df$y == 0, tilde_w1/N1, ifelse(df$y == 1, tilde_w2/N2, tilde_w3/N3))) 
  
  mdl_full <- ranger(y ~ ., data = df, num.trees = 100, mtry = 2)
  #Feature:
  idx1 <- WSP_resampling_unique(X, W, floor(0.1 * N))
  df1 <- df[idx1, ]
  w1_corr <- weights(X, X[idx1, ])$w
  mdl_sub1 <- ranger(y ~ ., data = df1, num.trees = 100, mtry = 2, case.weights = w1_corr)
  #Neyman:
  idx11 <- WSP_resampling_unique(X, tilde_W, floor(0.1 * N))
  df11 <- df[idx11, ]
  tilde_w1_corr <- weights(X, X[idx11, ])$w
  mdl_sub11 <- ranger(y ~ ., data = df11, num.trees = 100, mtry = 2, case.weights = tilde_w1_corr)
  
  idx2 <- WSP_resampling_unique(X, W, floor(0.5 * N))
  df2 <- df[idx2, ]
  w2_corr <- weights(X, X[idx2, ])$w
  mdl_sub2 <- ranger(y ~ ., data = df2, num.trees = 100, mtry = 2, case.weights = w2_corr)
  idx22 <- WSP_resampling_unique(X, tilde_W, floor(0.5 * N))
  df22 <- df[idx22, ]
  tilde_w2_corr <- weights(X, X[idx22, ])$w
  mdl_sub22 <- ranger(y ~ ., data = df22, num.trees = 100, mtry = 2, case.weights = tilde_w2_corr)
  
  val <- simulate_radial_data(0.5*N)
  val_df <- data.frame(X1 = val$X[, 1], X2 = val$X[, 2], y = val$y)
  
  acc_full <- mean(predict(mdl_full, val_df)$predictions == val_df$y)
  acc_sub1 <- mean(predict(mdl_sub1, val_df)$predictions == val_df$y)
  acc_sub2 <- mean(predict(mdl_sub2, val_df)$predictions == val_df$y)
  acc_sub11 <- mean(predict(mdl_sub11, val_df)$predictions == val_df$y)
  acc_sub22 <- mean(predict(mdl_sub22, val_df)$predictions == val_df$y)
  
  results <- rbind(
    results,
    data.frame(Method = "Full", Accuracy = acc_full),
    data.frame(Method = "Sub10%(Neyman)", Accuracy = acc_sub1),
    data.frame(Method = "Sub50%(Neyman)", Accuracy = acc_sub2),
    data.frame(Method = "Sub10%(Sqrt)", Accuracy = acc_sub11),
    data.frame(Method = "Sub50%(Sqrt)", Accuracy = acc_sub22)
  )
}

# Plot
ggplot(results, aes(x = Method, y = Accuracy, fill = Method)) +
  geom_boxplot(width = 0.5) +
  ylab("Accuracy") +
  ggtitle("Prediction Accuracy (50 Simulations)") +
  theme_minimal() +
  theme(legend.position = "none")
