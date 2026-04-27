## Quadratic Programming solving weights: 

solve_qp <- function(Q, c, tol = 1e-6, max_iter = 1000, step_size = 0.01) {
  # Q: Quadratic matrix
  # c: Linear vector
  # tol: Convergence tolerance
  # max_iter: Maximum number of iterations
  # step_size: Step size for gradient descent
  
  n <- nrow(Q)  # Number of variables (weights)
  
  # Initialize weights
  w <- rep(1 / n, n)  # Start with uniform weights
  
  for (iter in 1:max_iter) {
    # Compute gradient of objective function: grad = Q %*% w + c
    grad <- Q %*% w + c
    
    # Update weights using gradient descent
    w_new <- w - step_size * grad
    
    # Non-negativity: w_i >= 0
    w_new <- pmax(w_new, 0)
    
    # Normalize: sum(w_i) = 1
    w_new <- w_new / sum(w_new)
    
    # Check for convergence: l2(w_new - w) < tol
    if (sqrt(sum((w_new - w)^2)) < tol) {
      message("Converged in ", iter, " iterations.")
      break
    }
    
    # Update weights for the next iteration
    w <- w_new
  }
  
  if (iter == max_iter) {
    message("Maximum iterations reached. Convergence may not be achieved.")
  }
  
  return(w)
}


Z_dist <- as.matrix(dist(X.sub)) 
Q <- Z_dist
c <- -rowSums(Z_dist)

# Solve QP
weights <- solve_qp(Q, c)
print(weights)

#-------------------------------------------------------------------------------
# Using quadprog package: 
#-------------------------------------------------------------------------------
library(quadprog)
library(pdist)

X.full <- as.matrix(df[, c("X1", "X2")]) # Full data, just X
wsp_subsample_idx <- WSP_resampling(X, W, n)
wsp_subsample <- df[wsp_subsample_idx,]
X.sub <- wsp_subsample[, c("X1", "X2")] # subsample, just X (smaller x)

# Pairwise distances
Dist <- as.matrix(pdist(X.full, X.sub)) # Pairwise distance between X.full and X.sub
dist <- as.matrix(dist(X.sub)) # Pairwise distance matrix of X.sub

# Sum to 1 Constraints (so we only need to compute n-1 weights)
n_sub <- nrow(X.sub)
A <- rbind(rep(1, n_sub), diag(n_sub))  # Equality and non-negativity constraints
b <- c(1, rep(0, n_sub))             # Constraint  

# Full quadratic matrix Q (n x n)
Q_full <- 2 * dist  # Scale pairwise distances by 2

# Adjust for the sum-to-one constraint 
Q_11 <- Q_full[-n_sub, -n_sub]               # Top-left (n-1 x n-1)
Q_1n <- Q_full[-n_sub, n_sub, drop = FALSE]  # Distances to the last point
Q_adj <- Q_11 - Q_1n %*% t(rep(1, n_sub - 1)) 
Q_adj <- (Q_adj+t(Q_adj))/2  # Make it be symmetric 






















