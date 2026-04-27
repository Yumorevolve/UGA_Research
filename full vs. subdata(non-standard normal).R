source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Model-free/R codes/WSP_1.14.R")
library(ggplot2)
library(MASS)  # For non-standard normal generation
set.seed(2025)

# ---- Step 1: Simulate Non-Standard Normal Data ----
simulate_nonstandard_data <- function(N) {
  mean_vector <- c(2, -3)   
  cov_matrix <- matrix(c(2, 0.5, 0.5, 3), ncol = 2)  
  X <- MASS::mvrnorm(N, mu = mean_vector, Sigma = cov_matrix)  
  
  # Compute the radial distance
  r <- sqrt(rowSums((X - mean_vector)^2))
  
  # Compute 3rd and 95th percentiles for class separation
  r_3rd <- quantile(r, 0.03)
  r_95th <- quantile(r, 0.95)
  
  # Assign class labels based on radial distance
  y <- rep(0, N)  
  y[r > r_95th] <- 1     
  y[r < r_3rd] <- 2      
  y <- as.factor(y)
  
  return(list(X = X, y = y))
}

# Simulate data
N <- 2500  
data <- simulate_nonstandard_data(N)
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

# ---- Step 2: Compute Class Sizes ----
N1 <- sum(df$y == 0)
N2 <- sum(df$y == 1)
N3 <- sum(df$y == 2)

# ---- Step 3: Compute Sample Standard Deviation for Each Class ----
#sigma1 <- sqrt(mean(apply(df[df$y == 0, c("X1", "X2")], 2, var)))  
#sigma2 <- sqrt(mean(apply(df[df$y == 1, c("X1", "X2")], 2, var)))  
#sigma3 <- sqrt(mean(apply(df[df$y == 2, c("X1", "X2")], 2, var)))  

sigma1 <- sqrt(mean(diag(var(df[df$y == 0, c("X1", "X2")]))))  
sigma2 <- sqrt(mean(diag(var(df[df$y == 1, c("X1", "X2")]))))  
sigma3 <- sqrt(mean(diag(var(df[df$y == 2, c("X1", "X2")]))))  

# ---- Step 4: Compute Weights Using sqrt(N_k) * sigma_k ----
w1 <- sqrt(N1)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.7073612
w2 <- sqrt(N2)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.1649044
w3 <- sqrt(N3)/(sqrt(N1) + sqrt(N2) + sqrt(N3)) # 0.1277344

# ---- Step 5: Assign Weights to Each Observation ---- (instance wise)
W <- ifelse(df$y == 0, w1/N1, ifelse(df$y == 1, w2/N2, w3/N3))

# ---- Step 6: Perform Weighted Subsampling ----
N = 2500
n = 500
X <- as.matrix(df[, c("X1", "X2")])  
wsp_subsample_idx <- WSP_resampling(X, W, n)
wsp_subsample <- df[wsp_subsample_idx,]

# ---- Step 7: Plot Subsampled Data ----
ggplot(wsp_subsample, aes(x = X1, y = X2, color = y, shape = y)) +
  geom_point(alpha = 0.7, size = 3) +  
  scale_color_manual(values = c("green", "brown", "yellow")) +  
  scale_shape_manual(values = c(16, 17, 15)) +  
  ggtitle('Subsampled Data Using sqrt(N_k) * sigma_k Allocation') +
  theme_minimal() +
  xlab('X1') +
  ylab('X2') +
  theme(legend.title = element_blank())
