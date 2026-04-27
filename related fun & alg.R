#### Related Functions & Algorithms 

#---------------------------------------
## Energy Distance (weighted/unweighted)
#---------------------------------------
energy_dist <- function(X, Y, w_x = NULL, w_y = NULL){
  # X: n x d matrix representing sampled points in support of X  
  # Y: M x d matrix distributed with F, target function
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
  # W: normalized importance weights vector for Y, m-dimensional
  # Y: sample with edf F_y, M x d matrix
  # Z: subsample selected from Y, n x d matrix, n is size of the resample 
  
  Z = matrix(0, nrow = n, ncol = ncol(Y))
  w_ed <- numeric(nrow(Y))            # collecting temporal weighted energy distance for each m = 1...M, M-dimensional vector
  Y_dist <- as.matrix(dist(Y))        # pairwise distance matrix for Y
  
  # Greedy Initialization: 
  for(i in 1:n){
    T2 = 0
    # Weighted energy distance for each candidate:
    for(m in 1:nrow(Y)){
      if(i > 1){
        for(j in 1:(i-1)){
          T2 <- T2 + (2 / i^2) * sqrt(sum((Y[m,] - Z[j, ])^2))  # second term
        }
      }
      w_ed[m] <- (2/i)*(Y_dist[m,] %*% W) - T2
    }
    Z[i,] <- Y[which.min(w_ed),] # locate the index such that weighted energy distance is the smallest 
  }
  #print(dim(Z))
  
  # Compute energy distance using current initial sample before first round of point refinement: 
  w_ed.current <- energy_dist(Z, Y, w_y = W) 
  #print(w_ed.current)
  
  # Point Refinement: 
  iter = 0
  # First start the while loop definitely
  while(TRUE){
    iter = iter + 1
    for(i in 1:n){
      # Weighted energy distance for each candidate:
      for(m in 1:ncol(Y)){
        T2 <- (2 / n^2) * sum(sqrt(rowSums((Y[m,] - Z[-i,])^2))) # Z[-i,] matrix excluding the current index i
        w_ed[m] <- (2/n)*(Y_dist[m,] %*% W) - T2
      }
      Z[i,] <- Y[which.min(w_ed),] # locate the index such that weighted energy distance is the smallest 
    }
    w_ed.new <- energy_dist(Z, Y, w_y = W) # This is updating the energy distance after each round of point refinement 
    if (abs(w_ed.new - w_ed.current) > dev && iter <= max_iter) {
      # Update current energy distance and continue
      w_ed.current <- w_ed.new
    } else if (abs(w_ed.new - w_ed.current) > dev && iter > max_iter) {
      print("Stop: Maximum iterations reached but did not converge.")
      break
    } else if (abs(w_ed.new - w_ed.current) <= dev) {
      print("Stop: Convergence reached.")
      break
    }
  }
  #print(dim(Z))
  print(Z)
  print(w_ed.current)
}








