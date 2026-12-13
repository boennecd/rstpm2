# Use the same upstream coefficients in both R sessions. See README.md.
library(package = rstpm2)
source(file = "benchmark/data.R")
paths <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = paths) %in% 2:3)
fits <- readRDS(file = paths[1])

# Independent adaptive Gauss-Kronrod integral of the conditional likelihood
# times the normal density. Center the exponent to avoid underflow. Integrate
# twice with different subintervals to check the reference itself.
reference <- function(a, beta, breaks, tol) {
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

measure <- function(dat, beta, stress) {
    if (stress) beta[length(x = beta)] <- log(x = 4)
    model <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                   data = dat, df = 3, RandDist = "LogN", logtheta = 0)
    a <- model@args
    a$init <- beta
    a$return_type <- "objective"
    target <- reference(a = a, beta = beta, breaks = c(-Inf, -4, 0, 4, Inf), tol = 1e-12)
    check <- reference(a = a, beta = beta, breaks = c(-Inf, -2, 2, Inf), tol = 1e-10)
    stopifnot(max(abs(x = check - target)) < 1e-9)
    # Check individual contributions too. Errors with opposite signs can cancel.
    groups <- split(x = seq_len(length.out = nrow(x = dat)), f = a$cluster)
    subsets <- lapply(X = groups, FUN = function(i) {
        part <- a
        for (field in c("X", "XD", "X1")) part[[field]] <- a[[field]][i, , drop = FALSE]
        for (field in c("cluster", "bhazard", "offset", "wt", "event", "time", "Z"))
            part[[field]] <- a[[field]][i]
        part
    })
    cases <- expand.grid(order = c(3, 5, 9, 15, 25, 41, 63), adaptive = c(FALSE, TRUE))
    cases$n <- nrow(x = dat)
    cases$stress <- stress
    cases$reference <- sum(target)
    cases$ref_diff <- abs(x = sum(check) - sum(target))
    cases$loglik <- cases$cluster_error <- NA_real_
    for (i in seq_len(length.out = nrow(x = cases))) {
        loglik <- function(a) {
            a$adaptive <- cases$adaptive[i]
            k <- cases$order[i]
            if (is.null(x = a$order)) {
                a$gauss_x <- rule$x
                a$gauss_w <- rule$w
            } else a$order <- k
            -.Call("model_output", a, PACKAGE = "rstpm2")
        }
        if (is.null(x = a$order)) rule <- fastGHQuad::gaussHermiteData(n = cases$order[i])
        cases$loglik[i] <- loglik(a = a)
        parts <- vapply(X = subsets, FUN = loglik, FUN.VALUE = 0)
        stopifnot(abs(x = sum(parts) - cases$loglik[i]) < 1e-8)
        cases$cluster_error[i] <- max(abs(x = parts - target))
    }
    cases$error <- abs(x = cases$loglik - cases$reference)
    cases
}

rows <- list()
for (large in c(FALSE, TRUE)) {
    dat <- if (large) sample_data(groups = 300, size = 8, censor = TRUE) else
        sample_data(groups = 200, size = 2, censor = FALSE)
    key <- paste(nrow(x = dat), "TRUE", 15, sep = "/")
    for (stress in c(FALSE, TRUE))
        rows[[length(x = rows) + 1L]] <- measure(dat = dat, beta = fits[[key]]$coef,
                                                stress = stress)
}
results <- do.call(what = rbind, args = rows)
saveRDS(object = results, file = paths[2])
if (length(x = paths) == 3L) {
    old <- readRDS(file = paths[3])
    stopifnot(identical(x = old[1:6], y = results[1:6]))
    results$upstream_error <- old$error
    results$change <- results$error - old$error
    results$cluster_change <- results$cluster_error - old$cluster_error
    print(x = results, digits = 7)
    stopifnot(all(is.finite(x = results$error)), max(results$change) < 1e-7,
              max(results$cluster_change) < 1e-7)
}
