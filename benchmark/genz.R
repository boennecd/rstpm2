# Rscript --vanilla benchmark/genz.R results.csv
library(package = rstpm2)

# A right-censored PH sample with a correlated intercept and slope.
set.seed(seed = 12)
id <- rep(x = 1:60, each = 5)
x <- rnorm(n = 300)
b <- rnorm(n = 60)
rate <- exp(x = .5*x + .5*b[id] + x*(.2*b[id] + .4*rnorm(n = 60)[id]))
y <- rexp(n = 300, rate = rate)
dat <- data.frame(y = pmin(y, 3), event = as.integer(x = y < 3), x = x, id = id)

fit <- function(z, control) {
    stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id), data = dat,
          df = 1, Z = z, RandDist = "LogN", logtheta = -1, control = control)
}

# Independent tensor sum, using the Fortran rule and the conditional PH
# likelihood in R. No mode search, adaptation or quadLik integration here.
reference <- function(model, n) {
    a <- model@args
    beta <- coef(object = model)
    fixed <- beta[seq_len(length.out = ncol(x = a$X))]
    eta <- as.vector(x = a$X %*% fixed)
    etaD <- as.vector(x = a$XD %*% fixed)
    stopifnot(all(etaD > 0), all(a$wt == 1), all(a$bhazard == 0))
    rule <- rstpm2:::gauss.quad.prob(n = n, dist = "normal")
    z <- as.matrix(x = a$Z)
    weights <- rule$weights
    if (ncol(x = z) == 1L) {
        effects <- matrix(data = rule$nodes * exp(x = beta[4]/2), ncol = 1L)
    } else {
        sd <- exp(x = beta[c(4, 6)] / 2)
        rho <- tanh(x = beta[5] / 2)
        cov <- outer(X = sd, Y = sd) * matrix(data = c(1, rho, rho, 1), nrow = 2)
        points <- expand.grid(rule$nodes, rule$nodes)
        effects <- as.matrix(x = points) %*% chol(x = cov)
        weights <- as.vector(x = outer(X = weights, Y = weights))
    }
    groups <- split(x = seq_along(along.with = eta), f = a$cluster)
    vapply(X = groups, FUN.VALUE = 0, FUN = function(i) {
        lp <- eta[i] + z[i, , drop = FALSE] %*% t(x = effects)
        ll <- colSums(x = a$event[i] * (lp + log(x = etaD[i])) - exp(x = lp))
        peak <- max(ll)
        peak + log(x = sum(weights * exp(x = ll - peak)))
    })
}

# Compare individual contributions so cancellation cannot hide a poor grid.
cluster_loglik <- function(model, beta) {
    a <- model@args
    a$init <- beta
    a$return_type <- "objective"
    groups <- split(x = seq_along(along.with = a$cluster), f = a$cluster)
    vapply(X = groups, FUN.VALUE = 0, FUN = function(i) {
        part <- a
        for (field in c("X", "XD", "X1"))
            part[[field]] <- a[[field]][i, , drop = FALSE]
        for (field in c("cluster", "bhazard", "offset", "wt", "event", "time"))
            part[[field]] <- a[[field]][i]
        part$Z <- if (is.matrix(x = a$Z)) a$Z[i, , drop = FALSE] else a$Z[i]
        -.Call("model_output", part, PACKAGE = "rstpm2")
    })
}

# The same level can give different numbers of points in 1D and 2D.
# Counts for the nested rules in quadLik 0.1.0.
rules <- function(dim) {
    orders <- if (dim == 1) c(9, 15, 19, 25, 31) else c(9, 15, 17, 19, 25)
    levels <- if (dim == 1) c(5, 10, 16) else c(5, 9, 10, 14, 16)
    points <- if (dim == 1) c(9, 19, 31) else c(37, 97, 133, 261, 285)
    rbind(data.frame(rule = "GH", setting = orders, points = orders^dim),
          data.frame(rule = "GK", setting = levels, points = points))
}

compare <- function(dim, adaptive, anchor, target) {
    z <- if (dim == 1) ~1 else ~x
    beta <- coef(object = anchor)
    score <- anchor@args$gradnegll(beta = beta)
    se <- sqrt(x = diag(x = vcov(object = anchor)))
    tab <- rules(dim = dim)
    controls <- lapply(X = seq_len(length.out = nrow(x = tab)), FUN = function(i) {
        k <- as.integer(x = tab$setting[i])
        if (tab$rule[i] == "GH") list(order = k, adaptive = adaptive) else
            list(genz.level = k, adaptive = adaptive)
    })
    # Warm up each fit and collect numerical comparisons outside timed runs.
    values <- lapply(X = controls, FUN = function(control) {
        m <- fit(z = z, control = control)
        stopifnot(m@details$convergence == 0,
                  identical(x = m@args$genz.level, y = control$genz.level))
        ll <- -m@minuslogl(beta = beta)
        parts <- cluster_loglik(model = m, beta = beta)
        stopifnot(is.finite(x = ll), abs(x = sum(parts) - ll) < 1e-8)
        c(ll_error = abs(x = ll - sum(target)),
          cluster_error = max(abs(x = parts - target)),
          score_diff = max(abs(x = m@args$gradnegll(beta = beta) - score)),
          coef_diff = max(abs(x = coef(object = m) - beta)),
          se_diff = max(abs(x = sqrt(x = diag(x = vcov(object = m))) - se)))
    })
    # Interleave the methods to limit the effect of changes in machine load.
    times <- matrix(data = NA_real_, nrow = nrow(x = tab), ncol = 7)
    for (j in seq_len(length.out = ncol(x = times))) {
        for (i in sample.int(n = nrow(x = tab))) {
            start <- proc.time()[["elapsed"]]
            m <- fit(z = z, control = controls[[i]])
            times[i, j] <- proc.time()[["elapsed"]] - start
            stopifnot(m@details$convergence == 0)
        }
    }
    ms <- 1000 * apply(X = times, MARGIN = 1, FUN = median)
    out <- data.frame(dim = dim, adaptive = adaptive, tab, ms = ms,
                      do.call(what = rbind, args = values))
    print(x = out, digits = 4, row.names = FALSE)
    stopifnot(all(is.finite(x = as.matrix(x = out[, 6:11]))))
    out
}

options(width = 140)
paths <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = paths) == 1L)
print(x = find.package(package = "rstpm2"))
print(x = sessionInfo())
rows <- list()
for (dim in 1:2) {
    z <- if (dim == 1) ~1 else ~x
    anchor <- fit(z = z, control = list(order = 31, adaptive = TRUE))
    target <- reference(model = anchor, n = 101)
    coarse <- reference(model = anchor, n = 81)
    cat("Dimension", dim, "reference change", abs(x = sum(target) - sum(coarse)),
        "worst cluster change", max(abs(x = target - coarse)), "\n")
    stopifnot(anchor@details$convergence == 0, abs(x = anchor@min + sum(target)) < 1e-7,
              max(abs(x = target - coarse)) < 1e-9)
    for (adaptive in c(TRUE, FALSE)) {
        rows[[length(x = rows) + 1L]] <- compare(dim = dim, adaptive = adaptive,
                                                  anchor = anchor, target = target)
        results <- do.call(what = rbind, args = rows)
        write.csv(x = results, file = paths[1], row.names = FALSE)
    }
}
# Accuracy checks on this sample, independent of timing.
high <- results[results$rule == "GK" & results$setting == 16 & results$adaptive, ]
stopifnot(nrow(x = high) == 2L, all(high$ll_error < 1e-5),
          all(high$coef_diff < 1e-4), all(high$score_diff < 1e-3))
cat("Checks passed. Results saved in", paths[1], "\n")
