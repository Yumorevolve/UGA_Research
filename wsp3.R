WSP_resampling3 <- function(Y, W, n, dev = 1e-6, max_iter = 100) {
  N <- nrow(Y)
  Y_dist <- as.matrix(dist(Y))              # Pairwise distance matrix
  weighted_dist.y <- c(Y_dist %*% W)        # Vector of weighted distances
  index <- numeric(n)                       # Stores selected indices
  dist.x <- numeric(N)                      # Used to build distance matrix for X
  selected <- rep(FALSE, N)                 # Track selected points
  
  # --- Greedy Initialization (with uniqueness enforced) ---
  index[1] <- which.min(weighted_dist.y)
  selected[index[1]] <- TRUE
  
  for (i in 2:n) {
    dist.x <- as.matrix(cbind(dist.x, Y_dist[, index[i - 1]]))  # Add new column
    obj <- weighted_dist.y - 1/i * rowSums(dist.x)              # Greedy objective
    obj[selected] <- Inf                                        # Prevent duplicates
    index[i] <- which.min(obj)
    selected[index[i]] <- TRUE
  }
  
  # --- Point Refinement Step ---
  w_ed.current <- 2 * sum(weighted_dist.y[index]) / n - sum(Y_dist[index, index]) / n^2
  iter <- 0
  repeat {
    iter <- iter + 1
    for (i in 1:n) {
      # Exclude current i from dist.x to recompute distances
      dist.x.partial <- dist.x[, -i, drop = FALSE]
      
      obj <- weighted_dist.y - 1/n * rowSums(dist.x.partial)
      obj[index[-i]] <- Inf  # Prevent assigning same point to multiple slots
      
      index[i] <- which.min(obj)
      dist.x[, i] <- Y_dist[, index[i]]  # Update ith column
    }
    
    w_ed.new <- 2 * sum(weighted_dist.y[index]) / n - sum(Y_dist[index, index]) / n^2
    if (abs(w_ed.new - w_ed.current) < dev || iter >= max_iter) {
      break
    } else {
      w_ed.current <- w_ed.new
    }
  }
  
  return(index)
}
