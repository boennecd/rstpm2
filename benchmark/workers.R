# Run from the repository root with the installed PR on the library path.
library(package = rstpm2)
paths <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = paths) == 3L)
load_worker <- function(dir) {
    lib <- dyn.load(x = file.path(dir, "src", paste0("workers", .Platform$dynlib.ext)))
    getNativeSymbolInfo(name = "time_workers", PACKAGE = lib)$address
}
workers <- lapply(X = paths[1:2], FUN = load_worker)
rounds <- as.integer(x = Sys.getenv(x = "ROUNDS", unset = "20"))
threads <- as.integer(x = strsplit(x = Sys.getenv(x = "WORKERS", unset = "1,2,4"),
                                  split = ",", fixed = TRUE)[[1]])
stopifnot(rounds > 0L, length(x = threads) > 0L, all(threads > 0L))
print(x = sessionInfo())

set.seed(seed = 12)
id <- rep(x = 1:60, each = 5)
x <- rnorm(n = 300)
b <- rnorm(n = 60)
rate <- exp(x = .5*x + .5*b[id] + x*(.2*b[id] + .4*rnorm(n = 60)[id]))
y <- rexp(n = 300, rate = rate)
dat <- data.frame(y = pmin(y, 3), event = as.integer(x = y < 3), x = x, id = id)
make_model <- function(z) {
    stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id), data = dat,
          df = 1, Z = z, RandDist = "LogN", logtheta = -1)
}
models <- list(make_model(z = ~1), make_model(z = ~x))
extra <- matrix(data = rnorm(n = 300*17), nrow = 300)
cases <- data.frame(dim = c(1, 1, 1, 2, 2, 2), adaptive = c(FALSE, TRUE, TRUE, FALSE, TRUE, TRUE),
                    wide = seq_len(length.out = 6) == 3, rule = c(rep(x = "GH9", times = 5), "GK10"),
                    pairs = c(1200L, 800L, 400L, 80L, 60L, 40L))
measure <- function(i, n, rounds) {
    model <- models[[cases$dim[i]]]
    a <- model@args
    a$adaptive <- cases$adaptive[i]
    beta <- coef(object = model)
    if (cases$wide[i]) {
        # More coefficients than Armadillo can keep in inline storage.
        a$X <- cbind(a$X, extra)
        a$XD <- cbind(a$XD, 0*extra)
        beta <- append(x = beta, values = numeric(length = 17), after = 3)
        a$parscale <- rep(x = 1, times = length(x = beta))
    }
    a$init <- beta
    if (cases$rule[i] == "GK10") {
        a$frailty.rule <- "genz-keister"
        a$genz.level <- 10L
    }
    pairs <- if (rounds == 1L) 2L else cases$pairs[i]
    run <- function(j) .Call(workers[[j]], a, beta, n, pairs)
    results <- vector(mode = "list", length = 2L)
    times <- matrix(data = NA_real_, nrow = rounds, ncol = 2)
    for (r in seq_len(length.out = rounds)) {
        for (j in if (r %% 2L) 1:2 else 2:1) {
            results[[j]] <- run(j = j)
            times[r, j] <- results[[j]]$seconds
        }
        stopifnot(identical(x = results[[1]]$values, y = results[[2]]$values))
    }
    counts <- vapply(X = results, FUN = function(x) x$aligned + x$new, FUN.VALUE = 0)
    # Instrumented runs measure allocation counts only.
    if (!is.na(x = counts[1])) times[] <- NA_real_
    throughput <- n * pairs / apply(X = times, MARGIN = 2, FUN = median)
    ratio <- times[, 1] / times[, 2]
    spread <- if (is.na(x = counts[1])) IQR(x = ratio) else NA_real_
    summary <- data.frame(cases[i, 1:4], threads = n, before_alloc = counts[1],
                          after_alloc = counts[2], before = throughput[1], after = throughput[2],
                          speedup = median(x = ratio), iqr = spread)
    list(summary = summary, seconds = times)
}
rows <- list()
for (n in threads) {
    for (i in seq_len(length.out = nrow(x = cases))) {
        row <- measure(i = i, n = n, rounds = rounds)
        rows[[length(x = rows) + 1L]] <- row
        print(x = row$summary, digits = 4, row.names = FALSE)
    }
}
summaries <- lapply(X = rows, FUN = function(x) x$summary)
write.csv(x = do.call(what = rbind, args = summaries), file = paths[3], row.names = FALSE)
saveRDS(object = rows, file = paste0(paths[3], ".rds"))
