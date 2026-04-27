
wsp.resampling <- function(x, n, prob, tol = 1e-6, iter.max = 10){
  # support points resampling
  if (is.null(dim(x))) stop("x must be a matrix!")
  N <- nrow(x)
  x.dist <- as.matrix(dist(x))
  x.measure <- c(x.dist %*% prob)
  # initial sample
  idx <- c(which.min(x.measure))
  if (prob[idx[1]] < 1/N) idx[1] <- which.max(prob)
  for (i in 2:n){
    measure <- x.measure - apply(matrix(x.dist[,idx],ncol=(i-1)), 1, sum) / i
    idx <- c(idx, which.min(measure))
  }
  edist <- 2 * sum(x.measure[idx]) / n - sum(x.dist[idx,idx]) / n^2
  # iterative update for improvement
  iter <- 0
  while (TRUE){
    iter <- iter + 1
    for (i in 1:n){
      measure <- x.measure - apply(x.dist[,idx[-i]], 1, sum) / n
      idx[i] <- which.min(measure)
    }
    edist.new <- 2 * sum(x.measure[idx]) / n - sum(x.dist[idx,idx]) / n^2
    if ((edist-edist.new) < tol || iter > iter.max){
      break
    } else {
      edist <- edist.new
    }
  }
  return (idx)
}

N = 2500
n = 850
X <- as.matrix(df[, c("X1", "X2")]) #Full data, just X


wsp_subsample <- wsp.resampling(X, n, W)
#subdata_c <- df[wsp_subsample,]
#print(subdata_c)
table(wsp_subsample)

wsp_idx <- WSP_resampling(X, W, n)
#sort(wsp_idx)
table(wsp_idx)