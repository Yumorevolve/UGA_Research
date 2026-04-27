## Do not allow duplicates
WSP_resampling_unique <- function(Y, W, n, dev = 1e-6, max_iter = 100) {
  # Inputs:
  #   Y: N x d matrix of the full data
  #   W: length-N vector of normalized importance weights (sum to 1)
  #   n: number of support points to select
  #   dev: convergence threshold for refinement
  #   max_iter: maximum iterations for refinement
  
  N <- nrow(Y)
  if (n > N) stop("n cannot be greater than the number of rows in Y")
  
  # Compute pairwise distances once
  Y_dist <- as.matrix(dist(Y))                  
  weighted_dist_y <- as.vector(Y_dist %*% W)   
  
  # Initialize support points
  index <- numeric(n)
  chosen <- rep(FALSE, N)
  
  index[1] <- which.min(weighted_dist_y)
  chosen[index[1]] <- TRUE
  dist_x <- matrix(Y_dist[, index[1]], ncol = 1)
  
  for (i in 2:n) {
    score <- weighted_dist_y - (1 / i) * rowSums(dist_x)
    score[chosen] <- Inf
    index[i] <- which.min(score)
    chosen[index[i]] <- TRUE
    dist_x <- cbind(dist_x, Y_dist[, index[i]])
  }
  
  # Point Refinement with uniqueness preservation
  w_ed_current <- 2 * sum(weighted_dist_y[index]) / n - sum(Y_dist[index, index]) / n^2
  iter <- 0
  while (TRUE) {
    iter <- iter + 1
    for (i in 1:n) {
      # Exclude current i-th index temporarily from chosen
      temp_chosen <- chosen
      temp_chosen[index[i]] <- FALSE
      
      # Recompute score excluding dist_x[, i]
      score <- weighted_dist_y - (1 / n) * rowSums(dist_x[, -i, drop = FALSE])
      score[temp_chosen] <- Inf
      
      new_idx <- which.min(score)
      
      # Only update if it truly changes
      if (new_idx != index[i]) {
        chosen[index[i]] <- FALSE
        index[i] <- new_idx
        chosen[new_idx] <- TRUE
        dist_x[, i] <- Y_dist[, new_idx]
      }
    }
    
    # Recompute energy distance
    w_ed_new <- 2 * sum(weighted_dist_y[index]) / n - sum(Y_dist[index, index]) / n^2
    if (abs(w_ed_new - w_ed_current) < dev || iter >= max_iter) {
      break
    } else {
      w_ed_current <- w_ed_new
    }
  }
  
  return(index)
}


# Test: 
#N = 2500
#n = 850
#X <- as.matrix(df[, c("X1", "X2")]) #Full data, just X

#wsp_idx <- WSP_resampling_unique(X, W, n)
#sort(wsp_idx)
#table(wsp_idx)
#wsp_idx2 <- WSP_resampling(X, W, n) #original version
#table(wsp_idx2)

