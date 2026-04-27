## Prediction Performance using square root sampling: 

set.seed(2025)
library(ranger)
# load the wsp_resampling function for subdata selection
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
# load the correct_weights function for weights correction
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")

# Full data: 
# mtry: number of features used for each split in a tree 
df  # Full data, with X and y
X.full <- as.matrix(X) # convert to matrix of full data, with only X
tree_mdl_full <- ranger(y ~ ., data = df, num.trees = 100, mtry = 2, importance = "impurity") # do we need weights for full data? 
print(tree_mdl_full)

# Select training data from big data: 
# case1: 10% of N:
n_train1 <- floor(0.1*N)
training_idx1 <- WSP_resampling(X, W, n_train1)
training_data1 <- df[training_idx1, ]
training_df1 <- data.frame(X1 = training_data1$X1, X2 = training_data1$X2, y = as.factor(training_data1$y))
training_data1_weights <- weights(X.full, X.full[training_idx1,])$w # correction weights
tree_mdl_sub1 <- ranger(y ~ ., data = training_df1, num.trees = 100, mtry = 2, importance = "impurity", case.weights = training_data1_weights)
print(tree_mdl_sub1)

# case2: 50% of N: 
n_train2 <- floor(0.25*N)
training_idx2 <- WSP_resampling(X, W, n_train2)
training_data2 <- df[training_idx2, ]
training_df2 <- data.frame(X1 = training_data2$X1, X2 = training_data2$X2, y = as.factor(training_data2$y))
# error: matrix D in quadratic function is not positive definite???
training_data2_weights <- weights(X.full, X.full[training_idx2,])$w # correction weights
tree_mdl_sub2 <- ranger(y ~ ., data = training_df2, num.trees = 100, mtry = 2, importance = "impurity", case.weights = training_data2_weights)
print(tree_mdl_sub2)

# Simulate validation data: 
n_validation <- 0.1*N
validation_data <- simulate_radial_data(n_validation)
# Full data, with x and y:
validation_df <- data.frame(X1 = validation_data$X[, 1], X2 = validation_data$X[, 2], y = as.factor(validation_data$y))



# Prediction and Evaluation: 

# Predict on validation set
pred_full <- predict(tree_mdl_full, data = validation_df)$predictions
pred_sub1 <- predict(tree_mdl_sub1, data = validation_df)$predictions
pred_sub2 <- predict(tree_mdl_sub2, data = validation_df)$predictions

# Calculate accuracy
acc_full <- mean(pred_full == validation_df$y)
acc_sub1 <- mean(pred_sub1 == validation_df$y)
acc_sub2 <- mean(pred_sub2 == validation_df$y)

# Print accuracies
cat("Accuracy (Full data):", round(acc_full, 4), "\n")
cat("Accuracy (Subdata 10%):", round(acc_sub1, 4), "\n")
cat("Accuracy (Subdata 50%):", round(acc_sub2, 4), "\n")











