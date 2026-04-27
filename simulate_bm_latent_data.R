simulate_bm_latent_data <- function(N = 2500, space_range = c(0, 10), 
                                    upper_quantile = 0.8, lower_quantile = 0.3) {
  # Generate 2D X uniformly
  X <- matrix(runif(N * 2, space_range[1], space_range[2]), ncol = 2)
  
  # Path order: sum of coordinates
  order_idx <- order(X[,1] + X[,2])
  
  # Generate Brownian motion latent values
  latent <- cumsum(rnorm(N, mean = 0, sd = 1))
  
  # Map latent values back to original X order
  latent_full <- numeric(N)
  latent_full[order_idx] <- latent
  
  # Assign class labels based on thresholds
  threshold_upper <- quantile(latent_full, upper_quantile)
  threshold_lower <- quantile(latent_full, lower_quantile)
  
  y <- rep(1, N)
  y[latent_full > threshold_upper] <- 0  # Majority class
  y[latent_full <= threshold_lower] <- 2  # Most minority class
  y <- as.factor(y)
  
  list(
    X = X,
    latent = latent_full,
    y = y
  )
}
