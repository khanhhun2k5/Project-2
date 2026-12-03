# Trích nguyên văn từ causalXtreme (https://github.com/nicolagnecco/causalXtreme), GPL-3,
# tác giả Nicola Gnecco, Nicolai Meinshausen, Jonas Peters, Sebastian Engelke.
# Chỉ dùng để kiểm tra tính tương đương của bản port Python (test/test_ease_r_parity.py).

causal_tail_coeff <- function(v1, v2, k = floor(n ^ 0.4), to_rank = TRUE,
                              both_tails = TRUE){
  # number of observations
  n <- NROW(v1)

  # check k
  if (k <= 1 | k >= n) {
    stop("k must be greater than 1 and smaller than n.")
  }

  # rank variables?
  if (to_rank){
    r1 <- rank(v1, ties.method = "first") # ranks of v1
    r2 <- rank(v2, ties.method = "first") # ranks of v2
  } else{
    r1 <- v1
    r2 <- v2
  }

  # compute causal tail coefficient
  if (both_tails){
    k <- (k %/% 2) * 2
    1 / (k * n) * sum(2 * abs(r2[r1 > n - k / 2 | r1 <= k / 2] - (n + 1) / 2))
  } else{
    1 / (k * n) * sum(r2[r1 > n - k])
  }
}

causal_tail_matrix <- function(dat, k = floor(n ^ 0.4),
                               both_tails = TRUE){

  # get number of observations and variables
  n   <- NROW(dat)
  p   <- NCOL(dat)

  # rank variables
  ranked_dat <- apply(dat, 2, rank, ties.method = "first")

  # compute causal tail coefficient for all pairs of indices
  causal_mat <- sapply(1:p,
                       function(j){
                         sapply(1:p,
                                function(i){
                                  if (i == j){
                                    NA
                                  } else {
                                    causal_tail_coeff(ranked_dat[, i],
                                                      ranked_dat[, j], k,
                                                      to_rank = FALSE,
                                                      both_tails = both_tails)
                                  }
                                })
                       })

  # return data
  return(causal_mat)
}

ease <- function(dat, k = floor(n ^ 0.4),
                                    both_tails = TRUE){
  # set up variables
  n <- NROW(dat)
  d <- NCOL(dat)

  # compute causal tail matrix
  causal_mat <- causal_tail_matrix(dat, k, both_tails)

  # run Extremal Ancestral SEarch
  current_order <- add <- which.min(apply(causal_mat, 2, max, na.rm = TRUE))
  for (k in 2:d){
    causal_mat[add, ] <- NA
    avail <- (1:d)[-current_order]

    add <- if (k < d){
      avail[which.min(apply(causal_mat, 2, max, na.rm = TRUE)[avail])]
    } else {
      avail
    }
    current_order <- c(current_order, add)
  }

  order <- current_order

  # return causal order
  return(order)
}
