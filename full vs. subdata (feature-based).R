## Neyman Allocation Weights Assignment: 
# n_l proportional to sqrt(N_l)

source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/WSP_1.14.R")
library(ggplot2)
library(gridExtra)
set.seed(2025)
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
# estimate with trace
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
n = 500
X <- as.matrix(df[, c("X1", "X2")]) #Full data, just X
wsp_subsample_idx <- WSP_resampling(X, W, n)
wsp_subsample <- df[wsp_subsample_idx,]
#is.data.frame(wsp_subsample)
# subdata, with y and x:
wsp_subsample_df <- data.frame(X1 = wsp_subsample$X1, X2 = wsp_subsample$X2, y = as.factor(wsp_subsample$y))

p3 <- ggplot(wsp_subsample_df, aes(x = X1, y = X2, color = y, shape = y)) +
  geom_point(alpha = 0.7, size = 3) +  
  scale_color_manual(values = c("green", "brown", "yellow")) +  
  scale_shape_manual(values = c(16, 17, 15)) +  
  ggtitle('Subsample Simulated Radial Data with Three Classes (Feature-Based)') +
  theme_minimal() +
  xlab('X1') +
  ylab('X2') +
  theme(legend.title = element_blank())  
p3
#grid.arrange(p1, p2, p3, nrow = 2)

