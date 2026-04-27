#install.packages("ranger")
#df$y <- as.factor(df$y)

set.seed(2025)
library(ranger)
df  # Full data, with X and y
wsp_subsample_df # subdata, with X and y
tree_mdl_full <- ranger(y ~ ., data = df, num.trees = 100, mtry = 2, importance = "impurity")
print(tree_mdl_full)



# Select validation set (10% of the data)  
n_validation <- floor(0.1 * N)
validation_idx <- WSP_resampling(df, W, n_validation)  
validation_data <- df[validation_idx,]


#---- below is not needed, we could draw validation set from fresh tank ----#
# Update remaining data and renormalize weight:
remaining_data <- df[-validation_idx, ]
remaining_W <- W[-validation_idx]  # Update weights 
n_remain <- nrow(remaining_data)  # Remaining data size

# Update three stratum:
N1 <- sum(remaining_data$y == 0)
N2 <- sum(remaining_data$y == 1)
N3 <- sum(remaining_data$y == 2)

# Neyman Allocation's weights: 
w1 <- sqrt(N1)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.7455835
w2 <- sqrt(N2)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.1483067
w3 <- sqrt(N3)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.1061098

# Assigning new weights to each observation: 
W_new <- c(ifelse(remaining_data$y == 0, w1/N1, ifelse(remaining_data$y == 1, w2/N2, w3/N3))) # wi = wi/Ni normalized weights
#length(W_new) # Match with remaining data size

#-------- no needed ---------------------------------------------------------#



# Select training data from remaining data (90% of the data): 
# case1: 10% of N:
training_idx1 <- WSP_resampling(remaining_data, W_new, 0.1*n_remain)
training_data1 <- remaining_data[training_idx1, ]
tree_mdl_sub1 <- ranger(y ~ ., data = training_data1, num.trees = 100, mtry = 2, importance = "impurity")
print(tree_mdl_sub1)

# case2: 50% of N: 
training_idx2 <- WSP_resampling(remaining_data, W_new, 0.5*n_remain)
training_data2 <- remaining_data[training_idx2, ]
tree_mdl_sub2 <- ranger(y ~ ., data = training_data2, num.trees = 100, mtry = 2, importance = "impurity")
print(tree_mdl_sub2)


# Predictions:
pred_sub1 <- predict(tree_mdl_sub1, data = validation_data)$predictions
true_classes <- validation_data$y  # Actual class labels
# Calculate accuracy
tree_sub1.accuracy <- sum(pred_sub1 == true_classes) / length(true_classes)
print(paste("Accuracy:", round(tree_sub1.accuracy * 100, 2), "%"))

pred_sub2 <- predict(tree_mdl_sub2, data = validation_data)$predictions
tree_sub2.accuracy <- sum(pred_sub2 == true_classes) / length(true_classes)
print(paste("Accuracy:", round(tree_sub2.accuracy * 100, 2), "%"))



#------------------------------------------------------------------------------
# Using Residual Deviance D as performance metric: 
#------------------------------------------------------------------------------

# Create one-hot encoded matrix for true labels in validation data:
true_labels <- model.matrix(~ y - 1, data = validation_data)

# Add epsilon to avoid log(0)
epsilon <- 1e-15
pred_sub1 <- pmax(pred_sub1, epsilon)
pred_sub2 <- pmax(pred_sub2, epsilon)
# Compute residual deviance
resid_dev1 <- 2 * sum(true_labels * log(true_labels / pred_sub1), na.rm = TRUE)
resid_dev2 <- 2 * sum(true_labels * log(true_labels / pred_sub2), na.rm = TRUE)




#-------------------------------------------------------------------------------
# Repeat 500 times: 
#-------------------------------------------------------------------------------
set.seed(2025)
n_repeats <- 500
results <- data.frame(
  Method = rep(c("10% of N", "50% of N"), each = n_repeats),
  Residual_Deviance = numeric(2 * n_repeats)
)

pb <- txtProgressBar(min = 0, max = n_repeats, style = 3)  # Initialize progress bar

for (i in 1:n_repeats) {
  setTxtProgressBar(pb, i)  # Update progress bar
  cat("Iteration:", i, "out of", n_repeats, "\n")  # Print the current iteration
  
  # Select validation set (10% of the data)
  validation_idx <- WSP_resampling(df, W, floor(0.1 * N))  
  validation_data <- df[validation_idx,]
  
  # Update remaining data and weights
  remaining_data <- df[-validation_idx, ]
  remaining_W <- W[-validation_idx]
  n_remain <- nrow(remaining_data)
  
  # Neyman Allocation weights
  N1 <- sum(remaining_data$y == 0)
  N2 <- sum(remaining_data$y == 1)
  N3 <- sum(remaining_data$y == 2)
  w1 <- sqrt(N1) / (sqrt(N1) + sqrt(N2) + sqrt(N3))
  w2 <- sqrt(N2) / (sqrt(N1) + sqrt(N2) + sqrt(N3))
  w3 <- sqrt(N3) / (sqrt(N1) + sqrt(N2) + sqrt(N3))
  W_new <- ifelse(remaining_data$y == 0, w1 / N1, 
                  ifelse(remaining_data$y == 1, w2 / N2, w3 / N3))
  
  # Case 1: 10% of N
  training_idx1 <- WSP_resampling(remaining_data, W_new, floor(0.1 * n_remain))
  training_data1 <- remaining_data[training_idx1, ]
  tree_mdl_sub1 <- ranger(y ~ ., data = training_data1, num.trees = 100, 
                          mtry = 2, importance = "impurity", probability = TRUE)
  pred_sub1 <- predict(tree_mdl_sub1, data = validation_data)$predictions
  
  # Case 2: 50% of N
  training_idx2 <- WSP_resampling(remaining_data, W_new, floor(0.5 * n_remain))
  training_data2 <- remaining_data[training_idx2, ]
  tree_mdl_sub2 <- ranger(y ~ ., data = training_data2, num.trees = 100, 
                          mtry = 2, importance = "impurity", probability = TRUE)
  pred_sub2 <- predict(tree_mdl_sub2, data = validation_data)$predictions
  
  # Compute Residual Deviance
  true_labels <- model.matrix(~ y - 1, data = validation_data)
  epsilon <- 1e-15
  pred_sub1 <- pmax(pred_sub1, epsilon)
  pred_sub2 <- pmax(pred_sub2, epsilon)
  resid_dev1 <- 2 * sum(true_labels * log(true_labels / pred_sub1), na.rm = TRUE)
  resid_dev2 <- 2 * sum(true_labels * log(true_labels / pred_sub2), na.rm = TRUE)
  
  # Store results
  results$Residual_Deviance[i] <- resid_dev1
  results$Residual_Deviance[i + n_repeats] <- resid_dev2
}

close(pb) 

results  # Results table 

# Create violin plot
ggplot(results, aes(x = Method, y = Residual_Deviance, fill = Method)) +
  geom_violin(trim = FALSE, alpha = 0.7) +
  stat_summary(fun = median, geom = "point", shape = 23, size = 3, fill = "white") +
  labs(title = "Residual Deviance Distributions",
       x = "Training Set Size",
       y = "Residual Deviance") +
  theme_minimal()















