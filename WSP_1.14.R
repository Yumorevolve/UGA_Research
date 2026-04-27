## Weighted Support Points Resampling: 
WSP_resampling <- function(Y, W, n, dev = 10^-6, max_iter = 100){
  # W: normalized importance weights vector for Y, N-dimensional (N is population size)
  # Y: sample with edf F_y, N x d matrix
  # Z: subsample selected from Y, n x d matrix, n is size of the resample 
  
  N <- nrow(Y) 
  Y_dist <- as.matrix(dist(Y))              # Pairwise distance matrix for Y
  weighted_dist.y <- c(Y_dist %*% W)        # Store the vector computed by multiplying the pairwise distance matrix with the weights vector
  index <- numeric(n)                       # Initial value, all 0                      
  index[1] <- which.min(weighted_dist.y)    # Initial value
  dist.x <- c(numeric(N))                   # Initial value, all 0
  for(i in 2:n){
    dist.x <- as.matrix(cbind(dist.x, Y_dist[,index[i-1]])) # Update pairwise distance for X at current index
    index[i] <- which.min((weighted_dist.y) - 1/i*c(rowSums(dist.x)))
  }
  
  # Point Refinement: 
  w_ed.current <- 2 * sum(weighted_dist.y[index]) / n - sum(Y_dist[index,index]) / n^2
  iter <- 0
  while (TRUE){
    iter <- iter + 1
    for (i in 1:n){
      index[i] <- which.min((weighted_dist.y) - 1/n*c(rowSums(dist.x[,-i])))
      dist.x[, i] <- Y_dist[,index[i]] # Update dist.x's ith column
    }
    w_ed.new <- 2 * sum(weighted_dist.y[index]) / n - sum(Y_dist[index,index]) / n^2
    if (abs(w_ed.new - w_ed.current) < dev || iter > max_iter){
      break
    } else {
      w_ed.current <- w_ed.new
    }
  }
  return(index) # Output the index of each data point
}

