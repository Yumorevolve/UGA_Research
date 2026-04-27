# Run for multinomial only 
# Prediction output probabilities 
library(ranger)
library(caret)
library(ggplot2)
#library(proxy)  # for Manhattan distance matrix
library(dplyr)
library(class) # for KNN
library(ranger) # for RF
library(nnet) # for multinomial model


# Load helper functions
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/correct_weights.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulate_sparse_minority.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulated_radial_data.R")
#source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/model_fit2.R")


# Define metric functions:
accuracy_score <- function(predicted, true) {
  mean(predicted == true)
}

# Add AUC here:


N <- 2500
Multinom_results_macro <- data.frame(Iteration = integer(), Method = character(), F1 = numeric())
Multinom_results_wt <- data.frame(Iteration = integer(), Method = character(), F1 = numeric())
Multinom_results_acc <- data.frame(Iteration = integer(), Method = character(), F1 = numeric())

for (i in 1:2) {
  cat("Running multinomial iteration", i, "...\n")
  set.seed(2025 + i)
  
  # Simulate full training data
  train_data <- simulate_radial_data(N)
  train_df <- as.data.frame(train_data$X)
  colnames(train_df) <- paste0("X", seq_len(ncol(train_data$X)))
  train_df$y <- as.factor(train_data$y)
  
  #---- This part is for debug-----#
  #df <- train_df
  #feature_cols <- setdiff(colnames(df), "y")
  #X <- as.matrix(df[, feature_cols])
  
  #subsample_size <- floor(subsample_frac * N)
  #weight_list <- compute_weights_adaptive(df, feature_cols, subsample_size)
  #list(
    #full_mlogit  = multinom(y ~ ., data = df, trace = FALSE),
    #prop_mlogit  = fit_multinom_model(df, X, weight_list$W_prop,  subsample_size),
    #l2_mlogit    = fit_multinom_model(df, X, weight_list$W_l2,    subsample_size),
    #sqrl2_mlogit = fit_multinom_model(df, X, weight_list$W_sqrl2, subsample_size),
    #sqrt_mlogit  = fit_multinom_model(df, X, weight_list$W_sqrt,  subsample_size)
  #)
  #-------------------------------#
  
  # Fit multinomial models using new modular function
  models_10 <- run_multinom_methods(train_df, subsample_frac = 0.1)
  models_50 <- run_multinom_methods(train_df, subsample_frac = 0.5)
  
  # Simulate new validation data for this iteration
  val_data <- simulate_radial_data(as.integer(0.5 * N))
  val_df <- as.data.frame(val_data$X)
  colnames(val_df) <- paste0("X", seq_len(ncol(val_data$X)))
  val_df$y <- val_data$y
  
  plot_valdf <- plot_subsample(val_df, "validation dat")
  
  # Accuracy
  Multinom_results_acc <- rbind(
    Multinom_results_acc,
    data.frame(Iteration = i, Method = "Full", Accuracy = accuracy_score(predict(models_10$full_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub10% (Proportional)", Accuracy = accuracy_score(predict(models_10$prop_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub10% (L2 norm)", Accuracy = accuracy_score(predict(models_10$l2_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub10% (SqrL2 norm)", Accuracy = accuracy_score(predict(models_10$sqrl2_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub10% (Sqrt)", Accuracy = accuracy_score(predict(models_10$sqrt_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub50% (Proportional)", Accuracy = accuracy_score(predict(models_50$prop_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub50% (L2 norm)", Accuracy = accuracy_score(predict(models_50$l2_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub50% (SqrL2 norm)", Accuracy = accuracy_score(predict(models_50$sqrl2_mlogit, val_df, type = "class"), val_df$y)),
    data.frame(Iteration = i, Method = "Sub50% (Sqrt)", Accuracy = accuracy_score(predict(models_50$sqrt_mlogit, val_df, type = "class"), val_df$y))
    
  )
}


# Plot results:
# Set factor levels to maintain consistent order in the plot
Multinom_results_acc$Method <- factor(Multinom_results_acc$Method, levels = c(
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

# Compute mean accuracy for annotation
mean_df_acc <- Multinom_results_acc %>%
  group_by(Method) %>%
  summarise(mean_acc = mean(Accuracy), .groups = "drop")

y_max_acc <- max(Multinom_results_acc$Accuracy)

# Plot
ggplot(Multinom_results_acc, aes(x = Method, y = Accuracy, fill = Method)) +
  geom_boxplot(width = 0.5, outlier.shape = 21, alpha = 0.8) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray40", linewidth = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 8, size = 3, color = "black", alpha = 0.6) +
  geom_text(
    data = mean_df_acc,
    aes(x = Method, y = y_max_acc + 0.01, label = sprintf("%.3f", mean_acc)),
    inherit.aes = FALSE,
    size = 3.5
  ) +
  ylab("Accuracy") +
  ggtitle("Accuracy (50 Simulations) - Multinomial Logistic Regression") +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 25, hjust = 1),
    plot.title = element_text(hjust = 0.5)
  )






