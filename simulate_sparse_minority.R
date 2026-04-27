# Update on simulation data setting @ 6/17/2025
# Increase variation within minority classes 

simulate_sparse_minority <- function(N) {
  N_majority <- round(N * 0.93)
  N_minority1 <- round(N * 0.05)  # second minority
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






