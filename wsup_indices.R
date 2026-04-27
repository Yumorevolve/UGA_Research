#' SP-based unique subset selection (Algorithm 1 variant)
#'
#' @param X   n x p matrix/data.frame of features
#' @param n   desired subset size; if NULL, use gamma to decide
#' @param gamma splitting ratio in (0,1), n := min(N*gamma, N*(1-gamma))
#' @param wts  optional vector of length nrow(X) passed to support::sp(..., wts=)
#' @param standardize logical; standardize columns before SP (as in paper)
#' @param k_prefetch int; how many nearest neighbors to prefetch per SP (speed-up)
#' @param y   optional labels to return aligned splits
#' @return list with indices and splits
#'         idx_D1, idx_D2, S (support points), X1, X2, and y1,y2 if y given
#'
#' @examples
#' # idx <- wsup_indices(X, n=500, wts=my_weights)$idx_D1

library(support)
library(RANN)

wsup_indices <- function(
    X,
    n = NULL,
    gamma = NULL,
    wts = NULL,
    p,
    standardize = TRUE,
    k_prefetch = 10,
    y = NULL
) {
  stopifnot(is.matrix(X) || is.data.frame(X))
  X <- as.matrix(X)
  N <- nrow(X)
  if (is.null(n)) {
    if (is.null(gamma)) stop("Provide either n or gamma.")
    n <- min(ceiling(N * gamma), ceiling(N * (1 - gamma)))
  }
  if (n > N) stop("n cannot exceed N.")
  
  # Standardize columns 
  if (standardize) {
    mu  <- colMeans(X)
    sd_ <- apply(X, 2, sd); sd_[sd_ == 0] <- 1
    Xs  <- sweep(sweep(X, 2, mu, "-"), 2, sd_, "/")
  } else {
    Xs <- X
  }
  
  # Compute WSP in continuous space using sp
  #    This produces S (m x p) points, not necessarily in X.
  # OLD (likely causing the crash if p != ncol(X))
  # S <- support::sp(n = n, p = p, wts = wts, dist.samp = X)$sp
  
  # NEW (safe)
  S <- support::sp(n = n, p = ncol(X), wts = wts, dist.samp = X)$sp
  # or simply:
  # S <- support::sp(n = n, wts = wts, dist.samp = X)$sp
  
  
  # Sequential NN assignment (unique rows)
  #    Speed-up: prefetch top-k neighbors once; for each SP, pick first unused,
  #    else fall back to a one-off full scan for that SP
  if (!requireNamespace("RANN", quietly = TRUE)) {
    stop("Please install.packages('RANN')")
  }
  k <- min(k_prefetch, N)
  nn <- RANN::nn2(data = Xs, query = S, k = k)
  
  used <- rep(FALSE, N)
  idx  <- integer(n)
  
  for (i in seq_len(n)) {
    cand <- nn$nn.idx[i, ]
    if (!is.matrix(cand)) cand <- matrix(cand, nrow = 1)
    pick <- NA_integer_
    
    # take first unused from prefetch
    uu <- which(!used[cand])[1]
    if (!is.na(uu)) {
      pick <- cand[uu]
    } else {
      # fallback: full scan to nearest unused row
      d <- rowSums((Xs - matrix(S[i, ], N, ncol(Xs), byrow = TRUE))^2)
      d[used] <- Inf
      pick <- which.min(d)
    }
    
    idx[i] <- pick
    used[pick] <- TRUE
  }
  
  # D2 is the remaining rows
  idx_all <- seq_len(N)
  idx_D1  <- idx
  idx_D2  <- idx_all[!idx_all %in% idx_D1]
  
  out <- list(
    idx_D1 = idx_D1,
    idx_D2 = idx_D2,
    S      = S,
    X1     = X[idx_D1, , drop = FALSE],
    X2     = X[idx_D2, , drop = FALSE]
  )
  if (!is.null(y)) {
    out$y1 <- y[idx_D1]
    out$y2 <- y[idx_D2]
  }
  out
}
