# Install the two revisions in different libraries with the same compiler flags.
# From the feature checkout, run each revision in a fresh R process, e.g.
# R_LIBS=/tmp/base Rscript benchmark/frailty.R base.rds
# R_LIBS=/tmp/head Rscript benchmark/frailty.R head.rds base.rds
# Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 for both.
library(package = rstpm2)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) %in% 1:2)
reference <- if (length(x = args) == 2L) readRDS(file = args[2])
print(x = find.package(package = "rstpm2"))
print(x = sessionInfo())

source(file = "benchmark/data.R")

elapsed <- function(fun, times, batch) {
    invisible(x = fun())
    timings <- numeric(length = times)
    for (i in seq_len(length.out = times)) {
        start <- proc.time()[["elapsed"]]
        for (j in seq_len(length.out = batch)) fun()
        timings[i] <- proc.time()[["elapsed"]] - start
    }
    median(x = timings) * 1000 / batch
}

measure <- function(dat, adaptive, nodes, baseline) {
    fit <- function() stpm2(
        formula = Surv(time = y, event = event) ~ x + cluster(id), data = dat,
        RandDist = "LogN", control = list(nodes = nodes, adaptive = adaptive))
    model <- fit()
    beta <- coef(object = model)
    # Compare both implementations at exactly the same parameter vector.
    at <- if (is.null(x = baseline)) beta else baseline$coef
    objective <- function() model@minuslogl(beta = at)
    gradient <- function() model@args$gradnegll(beta = at)
    list(ms = c(fit = elapsed(fun = fit, times = 7L, batch = 1L),
                objective = elapsed(fun = objective, times = 7L, batch = 30L),
                gradient = elapsed(fun = gradient, times = 7L, batch = 20L)),
         coef = beta, nll = model@min, se = sqrt(x = diag(x = vcov(object = model))),
         prediction = predict(object = model, newdata = dat, type = "margsurv"),
         objective = objective(), gradient = gradient(),
         convergence = model@details$convergence)
}

results <- list()
for (large in c(FALSE, TRUE)) {
    dat <- if (large) sample_data(groups = 300, size = 8, censor = TRUE) else
        sample_data(groups = 200, size = 2, censor = FALSE)
    for (adaptive in c(FALSE, TRUE)) {
        orders <- if (adaptive) c(9, 15, 41) else c(9, 15)
        for (nodes in orders) {
            key <- paste(nrow(x = dat), adaptive, nodes, sep = "/")
            old <- reference[[key]]
            current <- measure(dat = dat, adaptive = adaptive, nodes = nodes, baseline = old)
            results[[key]] <- current
            cat(key, "convergence", current$convergence, "\n")
            print(x = current$ms)
            if (!is.null(x = old)) {
                print(x = old$ms / current$ms)
                fields <- c("coef", "nll", "se", "prediction", "objective", "gradient")
                print(x = vapply(X = fields, FUN = function(field)
                    max(abs(x = old[[field]] - current[[field]])), FUN.VALUE = 0))
            }
        }
    }
}
saveRDS(object = results, file = args[1])
