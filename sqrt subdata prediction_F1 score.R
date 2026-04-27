## Prediction Performance using square root sampling: 
library(ranger)
library(ggplot2)
library(gridExtra)
library(caret) # For computing F1 score
set.seed(2025)
# load the wsp_resampling function for subdata selection
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
# load wsp_resampling_unique: 
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_unique_05012025.R")
# load the correct_weights function for weights correction
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")

# Simulate the full data: source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
simulate_radial_data <- function(N) {
  # Generate 2D standard normal data
  X <- matrix(rnorm(N * 2), ncol = 2)
  
  # Compute the radial distance from the origin for each point
  r <- sqrt(rowSums(X^2))
  
  # Compute the 3rd and 95th percentiles of the radial distances
  r_3rd <- quantile(r, 0.03)
  r_95th <- quantile(r, 0.95)
  
  # Assign class labels based on radial distance quantiles
  y <- rep(0, N)  # Initialize majority class (Class 0)
  y[r > r_95th] <- 1      # First minority class (Class 1)
  y[r < r_3rd] <- 2       # Second minority class (Class 2)
  y <- as.factor(y)
  return(list(X = X, y = y))
}

# Simulate data
N <- 2500  # Full data size
data <- simulate_radial_data(N)
# Full data, with x and y:
df <- data.frame(X1 = data$X[, 1], X2 = data$X[, 2], y = as.factor(data$y))
ggplot(df, aes(x = X1, y = X2, color = y, shape = y)) +
  geom_point(alpha = 0.7, size = 3) +  
  scale_color_manual(values = c("green", "brown", "yellow")) +  
  scale_shape_manual(values = c(16, 17, 15)) +  
  ggtitle('Simulated Radial Data with Three Classes') +
  theme_minimal() +
  xlab('X1') +
  ylab('X2') +
  theme(legend.title = element_blank())  


# Three stratum:
N1 <- sum(df$y == 0) #2300
N2 <- sum(df$y == 1) #125
N3 <- sum(df$y == 2) #75


# Compute sample standard deviation for each class (feature-based variance estimation)
#sigma1 <- sqrt(mean(apply(df[df$y == 0, c("X1", "X2")], 2, var)))  # Class 0 #0.9362
#sigma2 <- sqrt(mean(apply(df[df$y == 1, c("X1", "X2")], 2, var)))  # Class 1 #2.061
#sigma3 <- sqrt(mean(apply(df[df$y == 2, c("X1", "X2")], 2, var)))  # Class 2 #0.121
# Estimate with trace
sigma1 <- sqrt(mean(diag(var(df[df$y == 0, c("X1", "X2")]))))  
sigma2 <- sqrt(mean(diag(var(df[df$y == 1, c("X1", "X2")]))))  
sigma3 <- sqrt(mean(diag(var(df[df$y == 2, c("X1", "X2")]))))  


# Neyman Allocation's weights: 
w1 <- (sqrt(N1) * sigma1) / (sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3)
w2 <- (sqrt(N2) * sigma2) / (sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3)
w3 <- (sqrt(N3) * sigma3) / (sqrt(N1) * sigma1 + sqrt(N2) * sigma2 + sqrt(N3) * sigma3)


# Assigning weights to each observation: 
W <- c(ifelse(df$y == 0, w1/N1, ifelse(df$y == 1, w2/N2, w3/N3))) # wi = wi/Ni normalized weights, weights input for WSP, M-dimensional vector

# Select subsamples based on Neyman allocation's weights: 
N = 2500
X <- as.matrix(df[, c("X1", "X2")]) #Full data, just X

# Full data: 
# mtry: number of features used for each split in a tree 
# oob.error: internal cross-validation (out of bag prediction error, set it to be true for saving computation time for large survival forests
df  # Full data, with X and y
tree_mdl_full <- ranger(y ~ ., data = df, num.trees = 100, mtry = 2, importance = "impurity") # do we need weights for full data? 
print(tree_mdl_full)

# Select training data from big data: 
# case1: 10% of N:
n_train1 <- floor(0.1*N)
training_idx1 <- WSP_resampling_unique(X, W, n_train1)
training_data1 <- df[training_idx1, ]
training_df1 <- data.frame(X1 = training_data1$X1, X2 = training_data1$X2, y = as.factor(training_data1$y))
training_data1_weights <- weights(X, X[training_idx1,])$w # correction weights
tree_mdl_sub1 <- ranger(y ~ ., data = training_df1, num.trees = 100, mtry = 2, importance = "impurity", case.weights = training_data1_weights)
print(tree_mdl_sub1)

# case2: 50% of N: 
n_train2 <- floor(0.5*N)
training_idx2 <- WSP_resampling_unique(X, W, n_train2)
training_data2 <- df[training_idx2, ]
training_df2 <- data.frame(X1 = training_data2$X1, X2 = training_data2$X2, y = as.factor(training_data2$y))
# error: matrix D in quadratic function is not positive definite???
training_data2_weights <- weights(X, X[training_idx2,])$w # correction weights
tree_mdl_sub2 <- ranger(y ~ ., data = training_df2, num.trees = 100, mtry = 2, importance = "impurity", case.weights = training_data2_weights)
print(tree_mdl_sub2)

# Simulate validation data: 
n_validation <- 0.1*N
validation_data <- simulate_radial_data(n_validation)
# Full data, with x and y:
validation_df <- data.frame(X1 = validation_data$X[, 1], X2 = validation_data$X[, 2], y = as.factor(validation_data$y))



# Prediction and Evaluation: 

# F1 Score calculation function
macro_f1_score <- function(predicted, true) {
  cm <- confusionMatrix(predicted, true)
  precision <- cm$byClass[, "Precision"]
  recall <- cm$byClass[, "Recall"]
  f1 <- 2 * precision * recall / (precision + recall)
  mean(f1, na.rm = TRUE)
}

# Compute macro F1 scores
f1_full <- macro_f1_score(pred_full, validation_df$y)
f1_sub1 <- macro_f1_score(pred_sub1, validation_df$y)
f1_sub2 <- macro_f1_score(pred_sub2, validation_df$y)

# Print F1 scores
cat("Macro F1 (Full data):", round(f1_full, 4), "\n")
cat("Macro F1 (Subdata 10%):", round(f1_sub1, 4), "\n")
cat("Macro F1 (Subdata 50%):", round(f1_sub2, 4), "\n")










