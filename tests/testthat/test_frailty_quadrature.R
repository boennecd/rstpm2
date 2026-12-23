frailty_sample <- function() {
    set.seed(seed = 12)
    id <- rep(x = 1:60, each = 5)
    x <- rnorm(n = 300)
    b <- rnorm(n = 60)
    rate <- exp(x = .5*x + .5*b[id] + x*(.2*b[id] + .4*rnorm(n = 60)[id]))
    y <- rexp(n = 300, rate = rate)
    data.frame(y = pmin(y, 3), event = as.integer(x = y < 3), x = x, id = id)
}

frailty_eval <- function(args, beta, what) {
    args$init <- beta
    args$return_type <- what
    as.vector(x = .Call("model_output", args, PACKAGE = "rstpm2"))
}

test_that(desc = "order and saved Hermite rules give the same marginal likelihood", code = {
    dat <- frailty_sample()
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1,
                 control = list(order = 12, adaptive = FALSE))
    a <- fit@args
    expect_identical(object = a$frailty.rule, expected = "gauss-hermite")
    expect_identical(object = a$order, expected = 12L)
    ref <- gauss.quad(n = 12, kind = "hermite")
    expect_equal(object = a$gauss_x, expected = ref$nodes, tolerance = 1e-12)
    expect_equal(object = a$gauss_w, expected = ref$weights, tolerance = 1e-12)
    a$frailty.rule <- NULL
    a$order <- NULL
    expect_equal(object = frailty_eval(args = a, beta = coef(object = fit), what = "objective"),
                 expected = fit@min, tolerance = 1e-12)
    expect_error(object = gsm.control(nodes = 9, order = 12), regexp = "same value")
})

test_that(desc = "two correlated effects agree with a direct normal tensor sum", code = {
    dat <- frailty_sample()
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                 data = dat, df = 1, Z = ~x, RandDist = "LogN", logtheta = -1,
                 control = list(nodes = 9))
    expect_equal(object = fit@details$convergence, expected = 0)
    x <- dat[1:5, ]
    b <- coef(object = fit)
    lp <- as.vector(x = fit@args$X[1:5, ] %*% b[1:3])
    expect_equal(object = predict(object = fit, newdata = x, type = "link"),
                 expected = lp, tolerance = 1e-10)
    v <- exp(x = b[4]) + 2*x$x*tanh(x = b[5]/2)*exp(x = (b[4]+b[6])/2) +
        x$x^2*exp(x = b[6])
    normal <- gauss.quad.prob(n = 9, dist = "normal")
    surv <- exp(x = -exp(x = lp + outer(X = sqrt(x = v), Y = normal$nodes)))
    expect_equal(object = predict(object = fit, newdata = x, type = "margsurv"),
                 expected = surv %*% normal$weights, tolerance = 1e-12)

    # Use the package's independent Fortran rule and a nonzero correlation.
    # Limit the reference to three clusters and hold the coefficients fixed.
    a <- fit@args
    keep <- a$cluster <= 3
    for (field in c("X", "XD", "Z", "X1"))
        a[[field]] <- a[[field]][keep, , drop = FALSE]
    for (field in c("cluster", "bhazard", "offset", "wt", "event", "time"))
        a[[field]] <- a[[field]][keep]
    beta <- c(-1, .2, 2, log(x = .08), .6, log(x = .04))
    ref <- function(beta, order) {
        rule <- gauss.quad.prob(n = order, dist = "normal")
        points <- expand.grid(rule$nodes, rule$nodes)
        weights <- as.vector(x = outer(X = rule$weights, Y = rule$weights))
        sd <- exp(x = beta[c(4, 6)] / 2)
        rho <- tanh(x = beta[5] / 2)
        covariance <- outer(X = sd, Y = sd) * matrix(data = c(1, rho, rho, 1), nrow = 2)
        effects <- as.matrix(x = points) %*% chol(x = covariance)
        eta <- as.vector(x = a$X %*% beta[1:3]) + a$Z %*% t(x = effects)
        log_h <- eta + log(x = as.vector(x = a$XD %*% beta[1:3]))
        ll <- rowsum(x = a$event * log_h - exp(x = eta), group = a$cluster)
        -sum(log(x = exp(x = ll) %*% weights))
    }
    target <- ref(beta = beta, order = 35)
    expect_lt(object = abs(x = target - ref(beta = beta, order = 45)), expected = 1e-11)
    gradient <- numDeriv::grad(func = ref, x = beta, order = 35)
    for (adaptive in c(FALSE, TRUE)) {
        a$adaptive <- adaptive
        a$order <- if (adaptive) 15L else 35L
        for (level in list(NULL, 16L)) {
            a$frailty.rule <- if (is.null(x = level)) "gauss-hermite" else "genz-keister"
            a$genz.level <- level
            value <- frailty_eval(args = a, beta = beta, what = "objective")
            score <- frailty_eval(args = a, beta = beta, what = "gradient")
            expect_lt(object = abs(x = value - target), expected = 1e-9)
            expect_lt(object = max(abs(x = score - gradient)), expected = 1e-7)
        }
    }
})

test_that(desc = "delayed entry conditions on marginal survival to entry", code = {
    dat <- frailty_sample()
    dat$start <- ifelse(test = dat$id %% 3 == 0, yes = 0, no = dat$y / 10)
    fit <- stpm2(formula = Surv(time = start, time2 = y, event = event) ~ x + cluster(id),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1,
                 control = list(order = 21))
    a <- fit@args
    b <- c(-1, .2, 2, -2)
    rule <- gauss.quad.prob(n = 60, dist = "normal", sigma = exp(x = b[4]/2))
    H <- exp(x = as.vector(x = a$X %*% b[1:3]))
    H0 <- numeric(length = nrow(x = dat))
    H0[dat$start > 0] <- exp(x = a$X0 %*% b[1:3])
    cluster_sum <- function(x) as.vector(x = rowsum(x = x, group = dat$id))
    marginal <- function(events, hazard) {
        ll <- outer(X = events, Y = rule$nodes) -
            outer(X = hazard, Y = exp(x = rule$nodes))
        sum(log(x = exp(x = ll) %*% rule$weights))
    }
    log_h <- log(x = H * as.vector(x = a$XD %*% b[1:3]))
    events <- cluster_sum(x = dat$event)
    expected <- -sum(dat$event * log_h) -
        marginal(events = events, hazard = cluster_sum(x = H)) +
        marginal(events = events * 0, hazard = cluster_sum(x = H0))
    for (adaptive in c(FALSE, TRUE)) {
        a$adaptive <- adaptive
        value <- frailty_eval(args = a, beta = b, what = "objective")
        expect_lt(object = abs(x = value - expected), expected = 1e-7)
    }
})

test_that(desc = "large clusters retain finite log likelihoods and gradients", code = {
    dat <- frailty_sample()
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1)
    a <- fit@args
    a$cluster[] <- 1L
    # A low variance keeps all conditional log likelihoods below log(DBL_MIN).
    beta <- c(3, .2, 2, -8)
    for (adaptive in c(FALSE, TRUE)) {
        a$adaptive <- adaptive
        value <- frailty_eval(args = a, beta = beta, what = "objective")
        score <- frailty_eval(args = a, beta = beta, what = "gradient")
        expect_gt(object = value, expected = 750)
        expect_true(object = all(is.finite(x = c(value, score))))
    }
})

test_that(desc = "interval censoring uses the correct rows within each cluster", code = {
    dat <- frailty_sample()
    dat$x[1] <- NA_real_
    dat$status <- rep_len(x = 0:3, length.out = nrow(x = dat))
    dat$upper <- ifelse(test = dat$status == 3, yes = dat$y + .2, no = Inf)
    fit <- stpm2(formula = Surv(time = y, time2 = upper, event = status,
                                type = "interval") ~ x + cluster(id),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1,
                 control = list(order = 15))
    a <- fit@args
    beta <- c(-1, .2, 2, -2)
    objective <- function(beta) frailty_eval(args = a, beta = beta, what = "objective")
    adaptive <- objective(beta = beta)
    a$adaptive <- FALSE
    a$order <- 45L
    expect_lt(object = abs(x = adaptive - objective(beta = beta)), expected = 1e-8)
    score <- frailty_eval(args = a, beta = beta, what = "gradient")
    ref <- numDeriv::grad(func = objective, x = beta)
    expect_lt(object = max(abs(x = score - ref)), expected = 1e-6)
})

test_that(desc = "normal frailty predictions include new offsets", code = {
    dat <- frailty_sample()
    dat$off <- .25
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id) + offset(off),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1)
    x <- dat[1:5, ]
    before <- predict(object = fit, newdata = x, type = "link")
    survival <- predict(object = fit, newdata = x, type = "margsurv")
    x$off <- x$off + .5
    after <- predict(object = fit, newdata = x, type = "link")
    expect_equal(object = after, expected = before + .5)
    expect_true(object = all(predict(object = fit, newdata = x, type = "margsurv") < survival))
})

test_that(desc = "Genz-Keister level selects the likelihood grid independently of prediction order", code = {
    dat <- frailty_sample()
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1,
                 control = list(genz.level = 16, order = 11))
    expect_equal(object = fit@details$convergence, expected = 0)
    a <- fit@args
    expect_identical(object = a$genz.level, expected = 16L)
    expect_length(object = a$gauss_x, n = 11L)
    b <- coef(object = fit)
    expect_equal(object = frailty_eval(args = a, beta = b, what = "objective"),
                 expected = fit@min, tolerance = 1e-12)
    other <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                   data = dat, df = 1, RandDist = "LogN", logtheta = -1,
                   control = list(genz.level = 16, order = 3))
    expect_identical(object = coef(object = other), expected = b)
    expect_identical(object = other@min, expected = fit@min)
    expect_length(object = other@args$gauss_x, n = 3L)
    # The first nontrivial nested rule in one dimension is exactly GH(3).
    # Holding the prediction order at 11 also detects an ignored level.
    a$genz.level <- 2L
    gh <- a
    gh$frailty.rule <- "gauss-hermite"
    gh$genz.level <- NULL
    gh$order <- 3L
    for (adaptive in c(FALSE, TRUE)) {
        a$adaptive <- gh$adaptive <- adaptive
        for (what in c("objective", "gradient"))
            expect_equal(object = frailty_eval(args = a, beta = b, what = what),
                         expected = frailty_eval(args = gh, beta = b, what = what),
                         tolerance = 1e-11)
    }
})

test_that(desc = "Genz-Keister fitting levels are single integers from 2 to 16", code = {
    for (level in list(1, 17, 3.5, NA_real_, Inf, c(3, 5), "5"))
        expect_error(object = gsm.control(genz.level = level), regexp = "2 to 16")
})

test_that(desc = "an invalid signed grid gives a useful error before optimisation", code = {
    dat <- frailty_sample()
    dat$id[] <- 1L
    dat$event[] <- 1L
    # Concentrate the conditional likelihood near the negative weight at 2.86.
    expect_error(object = stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                                data = dat, df = 1, RandDist = "LogN", logtheta = 0,
                                init = c(-2.86, 0, 1e-4),
                                control = list(genz.level = 16, adaptive = FALSE)),
                 regexp = "Invalid initial Genz-Keister likelihood")
})

test_that(desc = "the native likelihood validates its selected rule and supports legacy fits", code = {
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                 data = frailty_sample(), df = 1, RandDist = "LogN", logtheta = -1,
                 control = list(genz.level = 10))
    nll <- function(a) frailty_eval(args = a, beta = coef(object = fit), what = "objective")
    a <- fit@args
    expect_identical(object = a$frailty.rule, expected = "genz-keister")
    old <- a
    old$frailty.rule <- NULL
    expect_identical(object = nll(a = old), expected = nll(a = a))
    for (level in list(NULL, 1, 17, 3.5, NA_integer_, Inf, c(3, 5), "5")) {
        bad <- a
        bad["genz.level"] <- list(level)
        expect_error(object = nll(a = bad), regexp = "genz.level")
    }
    bad <- a
    bad$genz.level <- NULL
    expect_error(object = nll(a = bad), regexp = "genz.level")
    a$frailty.rule <- "unknown"
    expect_error(object = nll(a = a), regexp = "frailty.rule")
    a$frailty.rule <- "gauss-hermite"
    expect_error(object = nll(a = a), regexp = "genz.level")
    a["genz.level"] <- list(NULL)
    old <- a
    old$frailty.rule <- NULL
    expect_identical(object = nll(a = a), expected = nll(a = old))
    old$genz.level <- NULL
    expect_identical(object = nll(a = a), expected = nll(a = old))
    a$order <- 3.5
    expect_error(object = nll(a = a), regexp = "order")
})

test_that(desc = "wide random-intercept scores reuse storage across distinct clusters", code = {
    dat <- frailty_sample()
    fit <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                 data = dat, df = 1, RandDist = "LogN", logtheta = -1)
    a <- fit@args
    # Duplicate fixed-effect columns beyond Armadillo's inline capacity.
    # At zero added coefficients the new scores must match their originals.
    index <- rep(x = 1:3, times = 7)
    wide <- a
    wide$X <- a$X[, index]
    wide$XD <- a$XD[, index]
    wide$parscale <- a$parscale[c(index, 4)]
    beta <- c(-1, .2, 2, -2)
    extended <- append(x = beta, values = numeric(length = 18), after = 3)
    for (adaptive in c(FALSE, TRUE)) {
        wide$adaptive <- a$adaptive <- adaptive
        score <- frailty_eval(args = a, beta = beta, what = "gradient")
        expect_equal(object = frailty_eval(args = wide, beta = extended, what = "gradient"),
                     expected = score[c(index, 4)], tolerance = 1e-12)
    }
})
