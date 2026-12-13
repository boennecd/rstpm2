# Include the data from test_base.R and a larger, censored sample.
sample_data <- function(groups, size, censor) {
    set.seed(seed = 12345)
    id <- rep(x = seq_len(length.out = groups), each = size)
    n <- length(x = id)
    x <- rnorm(n = n)
    b <- rnorm(n = groups)
    y <- rexp(n = n, rate = exp(x = b[id] + x))
    end <- if (censor) rexp(n = n, rate = 0.3) else Inf
    data.frame(y = pmin(y, end), event = as.integer(x = y <= end), x = x, id = id)
}
