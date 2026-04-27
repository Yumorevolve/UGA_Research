# Update on simulation data setting @ 6/17/2025
# Increase variation within minority classes 
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/simulated_radial_data.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_wsp.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_opt.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_6.24(no point refinement).R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/wsp3.R")
source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/compute_weights_adaptive4.R")


set.seed(2025)
simulate_sparse_minority <- function(N) {
  # Set class sizes
  N_majority <- round(N * 0.93) #2325
  N_minority1 <- round(N * 0.05)  # second minority #125
  N_minority2 <- N - N_majority - N_minority1  # most minority
  
  # Majority: dense cluster at center
  X_majority <- matrix(rnorm(N_majority * 2), ncol = 2)
  y_majority <- rep(0, N_majority)
  
  # Second minority (brown): mid sparse ring
  theta1 <- runif(N_minority1, 0, 2 * pi)
  r1 <- rnorm(N_minority1, mean = 5, sd = 0.5)
  X_minority1 <- cbind(r1 * cos(theta1), r1 * sin(theta1))
  y_minority1 <- rep(1, N_minority1)
  
  # Most minority (yellow): most sparse ring
  theta2 <- runif(N_minority2, 0, 2 * pi)
  r2 <- rnorm(N_minority2, mean = 8, sd = 0.5)
  X_minority2 <- cbind(r2 * cos(theta2), r2 * sin(theta2))
  y_minority2 <- rep(2, N_minority2)
  
  X <- rbind(X_majority, X_minority1, X_minority2)
  y <- as.factor(c(y_majority, y_minority1, y_minority2))
  
  return(list(X = X, y = y))
}










# Subdata with three methods: (change to df_ori or df_sparse as needed)
N <- 60000
df <- df_sparse
#df <- df_ori
subsample_size <- 500
#X <- as.matrix(df[, c("X1", "X2")]) #Full data, just X
X <- as.matrix(df[, c("X1", "X2")])
feature_cols <- setdiff(colnames(df), "y")

weight_list <- compute_weights_adaptive4(df, feature_cols = feature_cols, n = subsample_size)
#idx_sqrl2 <- WSP_resampling(X, weight_list$W_sqrl2, n = subsample_size)
#idx_l2 <- WSP_resampling(X, weight_list$W_l2, n = subsample_size)
#idx_sqrt <- WSP_resampling(X, weight_list$W_sqrt, n = subsample_size)
#idx_prop <- WSP_resampling(X, weight_list$W_prop, n = subsample_size)

#df_sqrl2 <- df[idx_sqrl2, ]
#df_l2 <- df[idx_l2, ]
#df_sqrt <- df[idx_sqrt, ]
#df_prop <- df[idx_prop, ]


library(ggplot2)
library(gridExtra)

# Sparse dataset:
plot_dat_sparse <- ggplot(df_sparse, aes(x = X1, y = X2, color = y, shape = y)) +
  geom_point(alpha = 0.7, size = 3) +
  scale_color_manual(values = c("#1B9E77", "#D95F02", "#7570B3")) +
  scale_shape_manual(values = c(16, 17, 15)) +
  ggtitle("Big Data (Sparse Minority)") +
  theme_minimal() +
  xlab("X1") +
  ylab("X2") +
  theme(legend.title = element_blank())

# Original
plot_dat <- ggplot(df_ori, aes(x = X1, y = X2, color = y, shape = y)) +
  geom_point(alpha = 0.7, size = 3) +
  scale_color_manual(values = c("#1B9E77", "#D95F02", "#7570B3")) +
  scale_shape_manual(values = c(16, 17, 15)) +
  ggtitle("Big Data") +
  theme_minimal() +
  xlab("X1") +
  ylab("X2") +
  theme(legend.title = element_blank())

# using sp:
ratio <- subsample_size/N
out_l2 <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_l2, p = 2)
wsup_idx_l2 <- out_l2$idx_D1
wsup_df_l2 <- df[wsup_idx_l2, ]
plot_wsup_l2 <- plot_subsample(wsup_df_l2, "Subsample (n=500): using wsp (BM-L2 based weights)")

out_prop <- wsup_indices(X, n = subsample_size, gamma = ratio, wts = weight_list$W_prop, p = 2)
wsup_idx_prop <- out_prop$idx_D1
wsup_df_prop <- df[wsup_idx_prop, ]
plot_wsup_prop <- plot_subsample(wsup_df_prop, "Subsample (n=500): Proportional Weights")

# Plot subdata:
plot_subsample <- function(df_sub, title) {
  ggplot(df_sub, aes(x = X1, y = X2, color = y, shape = y)) +
    geom_point(alpha = 0.7, size = 3) +
    scale_color_manual(values = c("#1B9E77", "#D95F02", "#7570B3")) +  # 统一三色
    scale_shape_manual(values = c(16, 17, 15)) +
    ggtitle(title) +
    theme_minimal(base_size = 14) +
    xlab("X1") +
    ylab("X2") +
    theme(
      legend.title = element_blank(),
      plot.title = element_text(hjust = 0.5, face = "bold")
    )
}


plot_sqrl2 <- plot_subsample(df_sqrl2, "Subsample (n=500): sqrL2 norm")
plot_l2 <- plot_subsample(df_l2, "Subsample (n=500): L2 norm")
plot_sqrt <- plot_subsample(df_sqrt, "Subsample (n=500): Sqrt allocation")
plot_prop <- plot_subsample(df_prop, "Subsample (n=500): Proportional")
grid.arrange(plot_dat_sparse, plot_sqrl2, plot_l2, plot_sqrt, plot_prop, ncol = 5)

grid.arrange(plot_dat, plot_dat_sparse, ncol = 2)
