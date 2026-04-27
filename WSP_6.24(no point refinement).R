## WSP without the point refinement step" 
WSP_resampling2 <- function(Y, W, n){
  N <- nrow(Y) 
  Y_dist <- as.matrix(dist(Y))              
  weighted_dist.y <- c(Y_dist %*% W)        
  index <- numeric(n)                     
  index[1] <- which.min(weighted_dist.y)    
  dist.x <- c(numeric(N))                  
  
  for(i in 2:n){
    dist.x <- as.matrix(cbind(dist.x, Y_dist[,index[i-1]])) 
    index[i] <- which.min((weighted_dist.y) - 1/i*c(rowSums(dist.x)))
  }
  
  return(index)
}
