WSP_resampling <- function(Y, W, n, dev = 10^-6, max_iter = 100){
  N <- nrow(Y) 
  Y_dist <- as.matrix(dist(Y))
  weighted_dist.y <- c(Y_dist %*% W)
  index <- numeric(n)
  dist.x <- c(numeric(N))
  
  # Retrieve class info from global df$y
  y_labels <- df$y[rownames(Y)]
  class_labels <- levels(y_labels)
  N_vec <- setNames(as.numeric(table(y_labels)), names(table(y_labels)))
  class_counts <- setNames(rep(0, length(N_vec)), names(N_vec))
  
  index[1] <- which.min(weighted_dist.y)
  class_counts[as.character(y_labels[index[1]])] <- 1
  
  for(i in 2:n){
    dist.x <- as.matrix(cbind(dist.x, Y_dist[,index[i-1]]))
    valid_idx <- which(class_counts[as.character(y_labels)] < N_vec[as.character(y_labels)])
    criterion <- weighted_dist.y - rowSums(dist.x) / i
    criterion[-valid_idx] <- Inf
    index[i] <- which.min(criterion)
    class_counts[as.character(y_labels[index[i]])] <- class_counts[as.character(y_labels[index[i]])] + 1
  }
  
  # ---------- Point Refinement ----------
  w_ed.current <- 2 * sum(weighted_dist.y[index]) / n - sum(Y_dist[index, index]) / n^2
  iter <- 0
  while (TRUE) {
    iter <- iter + 1
    for (i in 1:n) {
      class_counts[as.character(y_labels[index[i]])] <- class_counts[as.character(y_labels[index[i]])] - 1
      valid_idx <- which(class_counts[as.character(y_labels)] < N_vec[as.character(y_labels)])
      criterion <- weighted_dist.y - rowSums(dist.x[, -i, drop = FALSE]) / n
      criterion[-valid_idx] <- Inf
      index[i] <- which.min(criterion)
      class_counts[as.character(y_labels[index[i]])] <- class_counts[as.character(y_labels[index[i]])] + 1
      dist.x[, i] <- Y_dist[, index[i]]
    }
    
    w_ed.new <- 2 * sum(weighted_dist.y[index]) / n - sum(Y_dist[index, index]) / n^2
    if (abs(w_ed.new - w_ed.current) < dev || iter > max_iter) break
    w_ed.current <- w_ed.new
  }
  
  return(index)
}
