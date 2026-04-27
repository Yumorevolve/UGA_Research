library(nloptr)

optimize_lnorm <- function(N_vec, sigma_vec, n_total) {
  m <- length(N_vec)
  
  # Ensure numeric types
  N_vec <- as.numeric(N_vec)
  sigma_vec <- as.numeric(sigma_vec)
  
  # Objective function: sum(sigma_i^2 * N_i / n_i)
  eval_f <- function(n) {
    sum((sigma_vec^2) * N_vec / n)
  }
  
  # Gradient of objective (optional but helps optimization)
  eval_grad_f <- function(n) {
    - (sigma_vec^2) * N_vec / (n^2)
  }
  
  # Equality constraint: sum(n_i) = n_total
  eval_g_eq <- function(n) {
    return(sum(n) - n_total)
  }
  
  # Jacobian of constraint (also optional but improves performance)
  eval_jac_g_eq <- function(n) {
    rep(1, m)
  }
  
  # Bounds: 1 <= n_i <= N_i
  lb <- rep(1, m)
  ub <- N_vec
  
  # Initial guess:
  n0 <- pmin(n_total * sqrt(N_vec) / sum(sqrt(N_vec)), N_vec)
  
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
  
  # Round to integers (still respect sum constraint)
  n_opt <- floor(res$solution)
  diff <- n_total - sum(n_opt)
  if (diff > 0) {
    idx <- order(res$solution - n_opt, decreasing = TRUE)
    n_opt[idx[1:diff]] <- n_opt[idx[1:diff]] + 1
  }
  
  return(list(
    n_opt = n_opt,
    sum_n = sum(n_opt),
    objective = eval_f(n_opt),
    status = res$status,
    message = res$message
  ))
}

# Test Example:
#N_vec <- c(2325,125,50)
#sigma_vec <- c(sigma1, sigma2, sigma3)
#n_total <- 500
#result <- optimize_lnorm(N_vec, as.numeric(sigma_l1_vec), n_total)
#print(result$n_opt)     # Optimal n_i values



