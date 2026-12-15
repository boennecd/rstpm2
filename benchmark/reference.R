# Independent adaptive Gauss-Kronrod integral of the conditional likelihood
# times the normal density. Center the exponent to avoid underflow. Integrate
# twice with different subintervals to check the reference itself.
intercept_reference <- function(a, beta, breaks, tol) {
    fixed <- beta[seq_len(length.out = ncol(x = a$X))]
    sd <- exp(x = beta[length(x = beta)] / 2)
    eta <- as.vector(x = a$X %*% fixed)
    etaD <- as.vector(x = a$XD %*% fixed)
    stopifnot(all(etaD > 0), all(a$Z == 1), all(a$wt == 1), all(a$bhazard == 0))
    groups <- split(x = seq_along(along.with = eta), f = a$cluster)
    vapply(X = groups, FUN.VALUE = 0, FUN = function(i) {
        log_density <- function(u) {
            lp <- outer(X = eta[i], Y = sd*u, FUN = "+")
            colSums(x = a$event[i] * (lp + log(x = etaD[i])) - exp(x = lp)) +
                dnorm(x = u, log = TRUE)
        }
        peak <- optimize(f = log_density, interval = c(-12, 12), maximum = TRUE)$objective
        scaled <- function(u) exp(x = log_density(u = u) - peak)
        integral <- sum(vapply(X = seq_len(length.out = length(x = breaks) - 1L),
            FUN.VALUE = 0, FUN = function(j)
                integrate(f = scaled, lower = breaks[j], upper = breaks[j+1L],
                          rel.tol = tol, abs.tol = tol)$value))
        peak + log(x = integral)
    })
}
