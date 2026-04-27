source("/Users/yumopeng/Desktop/Research UGA/Experimental Design and Big Data/Imbalanced Classification/R codes/related_fun & alg_new.R")
library(ggplot2)
#set.seed(2024)

# Current simulated dataset: 
# majority class '0'/green 
# middle minority class '1'/ red (seem to have large variability compared to other classes)
# most minority class '2'/yellow (small amount but concentrated around center)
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
#N <- 2500  # Full data size
#data <- simulate_radial_data(N)
#df <- data.frame(X1 = data$X[, 1], X2 = data$X[, 2], y = as.factor(data$y))
#ggplot(df, aes(x = X1, y = X2, color = y, shape = y)) +
  #geom_point(alpha = 0.7, size = 3) +  
  #scale_color_manual(values = c("green", "brown", "yellow")) +  
  #scale_shape_manual(values = c(16, 17, 15)) +  
  #ggtitle('Simulated Radial Data with Three Classes') +
  #theme_minimal() +
  #xlab('X1') +
  #ylab('X2') +
  #theme(legend.title = element_blank())  


