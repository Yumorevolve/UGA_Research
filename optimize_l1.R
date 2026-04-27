library(nloptr)

optimize_l1 <- function(D_vec, N_vec, n_total) {
  m <- length(D_vec)
  
  # Objective function: sum(D_j / (n_j * N_j))
  eval_f <- function(n) {
    sum(D_vec / (n * N_vec))
  }
  
  # Gradient: -D_j / (n_j^2 * N_j)
  eval_grad_f <- function(n) {
    -D_vec / (n^2 * N_vec)
  }
  
  # Equality constraint: sum(n_j) = n_total
  eval_g_eq <- function(n) {
    sum(n) - n_total
  }
  
  # Jacobian of constraint
  eval_jac_g_eq <- function(n) {
    rep(1, m)
  }
  
  # Bounds: 1 <= n_j <= N_j
  lb <- rep(1, m)
  ub <- N_vec
  
  # Initial guess: proportional to N_j
  n0 <- n_total * N_vec / sum(N_vec)
  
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
  
  # Round to integers and correct to match sum constraint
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
D_vec <- c(d0, d1, d2)     # Example dispersion scores
N_vec <- c(2325, 125, 50)       # Population sizes
n_total <- 500                # Desired subsample size
result <- optimize_l1(D_vec, N_vec, n_total)
print(result$n_opt) 

