# example code from Dr.Joseph
library(quadprog)
library(nloptr)

library(pdist)

weights=function(big,small){
  
  n=dim(small)[1]
  
  d0=apply(as.matrix(pdist(small,big)),1,mean) # initial 
  #print(d0)
  D0=as.matrix(dist(small)) # initial 
  
  one=rep(1,n-1)
  
  D=2*D0[-n,n]%*%t(one)-D0[-n,-n]
  
  D=(D+t(D))/2 # ensure symmetric
  
  d=d0[-n]-d0[n]*one-D0[-n,n]
  
  A=cbind(matrix(rep(-1,n-1),ncol=1),diag(n-1))
  
  a=solve.QP(Dmat=D,dvec=-d,Amat=A,bvec = c(-1,rep(0,n-1)))
  
  ED=function(w) drop(2*t(d)%*%w+t(w)%*%D%*%w)+2*d0[n]
  
  ed=ED(a$sol)
  
  w=pmax(c(a$sol,max(1-sum(a$sol))),10^(-16))
  
  return(list(w=w/sum(w),ed=ed))
  
}

# Get the weights: 
#X.full <- as.matrix(df[, c("X1", "X2")]) # Full data, just X
#wsp_subsample_idx <- WSP_resampling(X, W, n)
#wsp_subsample <- df[wsp_subsample_idx,]
#X.sub <- X.full[wsp_subsample_idx,] # subsample, just X (smaller x)
#weights(X.full, X.sub)
#sort(wsp_subsample_idx) # duplicates 

df <- df_ori
subsample_size <- 500
X <- as.matrix(df[, c("X1", "X2")])
weight_list <- compute_weights_adaptive(df, feature_cols = feature_cols, n = subsample_size)
idx_l2 <- WSP_resampling(X, weight_list$W_l2, n = subsample_size)
idx_sqrl2 <- WSP_resampling(X, weight_list$W_sqrl2, n = subsample_size)
idx_sqrt <- WSP_resampling(X, weight_list$W_sqrt, n = subsample_size)
idx_prop <- WSP_resampling(X, weight_list$W_prop, n = subsample_size)
X.sub <- as.data.frame(X[idx_l2,])# subsample, just X (smaller x)
weights(X, X.sub)$w
#sum(duplicated(X.sub))
X.sub$w <- weights(X, X.sub)$w
X.sub$y <- df$y[idx_l2]
df_l2$w <- weight_list$W_l2[idx_l2]
head(X.sub)
head(df_l2)
aggregate(w ~ y, data = X.sub, summary)

library(ggplot2)

ggplot(X.sub, aes(x = X1, y = X2, color = norm_w, shape = factor(y))) +
  geom_point(size = 1.8, alpha = 1.2) +
  scale_color_viridis_c(option = "D") +
  labs(title = "Normalized Assigned Weights Across All Classes",
       x = "X1", y = "X2", color = "w", shape = "Class") +
  theme_minimal()

ggplot(X.sub, aes(x = X1, y = X2, color = w_bal, shape = factor(y))) +
  geom_point(size = 1.8, alpha = 1.2) +
  scale_color_viridis_c(option = "D") +
  labs(title = "Balanced Correction Weights Across All Classes",
       x = "X1", y = "X2", color = "w", shape = "Class") +
  theme_minimal()

ggplot(X.sub, aes(x = X1, y = X2, color = w, shape = factor(y))) +
  geom_point(size = 1.8, alpha = 1.2) +
  scale_color_viridis_c(option = "D") +
  labs(title = "Correction Weights Across All Classes",
       x = "X1", y = "X2", color = "w", shape = "Class") +
  theme_minimal()

df$w <- weight_list$W_l2
ggplot(df, aes(x = X1, y = X2, color = w, shape = factor(y))) +
  geom_point(size = 1.8, alpha = 1) +
  scale_color_viridis_c(option = "D") +
  labs(title = "Assigned Weights Across All Classes (full data)",
       x = "X1", y = "X2", color = "w", shape = "Class") +
  theme_minimal()



plot_dat <- ggplot(X.sub, aes(x = X1, y = X2, color = y, shape = y)) +
  geom_point(alpha = 0.7, size = 3) +  
  scale_color_manual(values = c("green", "brown", "yellow")) +  
  scale_shape_manual(values = c(16, 17, 15)) +  
  ggtitle('Sub Data') +
  theme_minimal() +
  xlab('X1') +
  ylab('X2') +
  theme(legend.title = element_blank())  


# This is balance-normalization (class-wise)
normalize_instance_weights_by_class <- function(w, y, target_sum_per_class = 1) {
  y <- as.factor(y)
  class_totals <- tapply(w, y, sum)
  w_norm <- mapply(function(wi, yi) {
    wi / class_totals[[as.character(yi)]] * target_sum_per_class
  }, wi = w, yi = y)
  return(as.numeric(w_norm))
}

X.sub$w_bal <- normalize_instance_weights_by_class(X.sub$w, X.sub$y)
#X.sub$w_bal <- X.sub$w_bal / sum(X.sub$w_bal)

tapply(X.sub$w_bal, X.sub$y, sum)  

tapply(X.sub$w, X.sub$y, sum)



# Try 等比例normalized on assigned weights: This is normalized on assigned weights
# 原始 weight 向量（从数据中直接取出）
raw_weights <- df_l2$w

# Normalize: total sum = 1
normalized_weights <- raw_weights / sum(raw_weights)

# 验证总和
sum(normalized_weights)  # 应该是 1

df_l2$norm_w <- normalized_weights
X.sub$norm_w <- normalized_weights


df_weights <- data.frame(Index = 1:length(X.sub$w), Weight = X.sub$w)
print(df_weights, row.names = FALSE)
