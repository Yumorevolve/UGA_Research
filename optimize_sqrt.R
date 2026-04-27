library(nloptr)

optimize_sqrt <- function(N_vec, n_total) {
  K <- length(N_vec)
  
  # Ensure numeric types
  N_vec <- as.numeric(N_vec)
  
  # Objective: sum(N_i / n_i)
  eval_f <- function(n) {
    sum(N_vec / n)
  }
  
  # Gradient of the objective: -N_i / n_i^2
  eval_grad_f <- function(n) {
    - N_vec / (n^2)
  }
  
  # Equality constraint: sum(n_i) = n_total
  eval_g_eq <- function(n) {
    sum(n) - n_total
  }
  
  # Jacobian of the constraint: vector of 1s
  eval_jac_g_eq <- function(n) {
    rep(1, K)
  }
  
  # Bounds: 1 <= n_i <= N_i
  lb <- rep(1, K)
  ub <- N_vec
  
  # Initial guess: 
  n0 <- pmin(n_total * sqrt(N_vec) / sum(sqrt(N_vec)), N_vec)

  # Optimization
  res <- nloptr(
    x0 = n0,
    eval_f = eval_f,
    eval_grad_f = eval_grad_f,
    lb = lb,
    ub = ub,
    eval_g_eq = eval_g_eq,
    eval_jac_g_eq = eval_jac_g_eq,
    opts = list(
      algorithm = "NLOPT_LD_SLSQP",
      xtol_rel = 1e-6,
      maxeval = 1000
    )
  )
  
  # Round to integers and fix total if necessary
  n_opt <- floor(res$solution)
  diff <- n_total - sum(n_opt)
  if (diff > 0) {
    idx <- order(res$solution - n_opt, decreasing = TRUE)
    n_opt[idx[1:diff]] <- n_opt[idx[1:diff]] + 1
  }
  
  return(list(
    n_opt = n_opt,
    sum_n = sum(n_opt),
    objective_value = eval_f(n_opt),
    status = res$status,
    message = res$message
  ))
}

# Test Example:
#N_vec <- c(2325, 125, 50)       # Population sizes
#n_total <- 500                # Desired subsample size
#result <- optimize_sqrt(N_vec, n_total)
#print(result$n_opt)
