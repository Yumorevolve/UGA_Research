#### Related Functions & Algorithms 

#---------------------------------------
## Energy Distance (weighted/unweighted)
#---------------------------------------
energy_dist <- function(X, Y, w_x = NULL, w_y = NULL){
  # X: n x d matrix representing sampled points in support of X  
  # Y: M x d matrix distributed with F, target distribution
  # n: number of sampled points = nrow(X)
  # M: number of points taken from F = nrow(Y)
  # Weights are optional inputs
  # w_x: vector of weights for X
  # w_y: vector of weights for Y
  
  n = nrow(X)
  M = nrow(Y)
  T1 = 0 # First term of energy distance
  T2 = 0 # Second term of energy distance
  
  #Check to see if weights are available: 
  if(is.null(w_y) == TRUE){
    w_y <- rep(1/M, M)
  }
  if(is.null(w_x) == TRUE){
    w_x <- rep(1/n, n)
  }
  
  for(i in 1:nrow(X)){
    for(m in 1:nrow(Y)){
      T1 <- T1 + 2 * 1/w_x[i] * 1/w_y[m] * sqrt(sum((X[i,] - Y[m,])^2))
    }
  }
  for(i in 1:nrow(X)){
    for(j in 1:nrow(X)){
      T2 <- T2 + 1/w_x[i] * 1/w_x[j] * sqrt(sum((X[i,] - X[j,])^2))
    }
  }
  # Energy Distance:
  ed <- T1- T2
  return(ed)
}

#--------------------------
## Support Points Sampling
#--------------------------


## Weighted Support Points Resampling 
WSP_resampling <- function(Y, W, n, dev = 10^-6, max_iter = 100){
  # W: normalized importance weights vector for Y, M-dimensional (M is population size)
  # Y: sample with edf F_y, M x d matrix
  # Z: subsample selected from Y, n x d matrix, n is size of the resample 
  
  Z = matrix(0, nrow = n, ncol = ncol(Y))  # Subsample matrix
  w_ed <- numeric(nrow(Y))                 # Weighted energy distance for each m = 1...M
  Y_dist <- as.matrix(dist(Y))             # Pairwise distance matrix for Y
  index <- numeric(n)                      # Index of selected points in the original Y
  
  # Greedy Initialization: 
  for (i in 1:n) {
    T2 <- 0
    for (m in 1:nrow(Y)) {
      if (i > 1) {
        T2 <- sum(sapply(1:(i - 1), function(j) {
          (2 / i^2) * sqrt(sum((Y[m, ] - Z[j, ])^2))
        }))
      }
      w_ed[m] <- (2 / i) * (Y_dist[m, ] %*% W) - T2
    }
    Z[i, ] <- Y[which.min(w_ed), ]         # Select the point minimizing the weighted energy distance
    index[i] <- which.min(w_ed)           # Record the index of the selected point
  }
  
  # Compute energy distance using current initial sample before the first round of point refinement
  w_ed.current <- energy_dist(Z, Y, w_y = W)
  
  # Point Refinement: 
  iter = 0
  while(TRUE){
    iter = iter + 1
    cat("Iteration:", iter, "\n")  # Track the current iteration
    for (i in 1:n) {
      for (m in 1:nrow(Y)) {
        T2 <- sum(sapply(setdiff(1:n, i), function(j) {
          (2 / n^2) * sqrt(sum((Y[m, ] - Z[j, ])^2))
        }))
        w_ed[m] <- (2 / n) * (Y_dist[m, ] %*% W) - T2
      }
      Z[i, ] <- Y[which.min(w_ed), ]       # Refine the point minimizing the weighted energy distance
      index[i] <- which.min(w_ed)         # Update the index of the refined point
    }
    w_ed.new <- energy_dist(Z, Y, w_y = W) # Update energy distance after each round of refinement
    if (abs(w_ed.new - w_ed.current) > dev && iter <= max_iter) {
      w_ed.current <- w_ed.new
    } else if (abs(w_ed.new - w_ed.current) > dev && iter > max_iter) {
      break
    } else if (abs(w_ed.new - w_ed.current) <= dev) {
      break
    }
  }
  
  # Return both the subsample and the indices of the selected points
  return(index)
}










