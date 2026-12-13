# Rscript benchmark/compare.R old.rds new.rds
paths <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = paths) == 2L)
old <- readRDS(file = paths[1])
new <- readRDS(file = paths[2])
stopifnot(identical(x = names(x = old), y = names(x = new)), length(x = old) == 10L)
fields <- c("coef", "nll", "se", "prediction", "objective", "gradient")
summary_table <- lapply(X = names(x = old), FUN = function(key) {
    before <- old[[key]]
    after <- new[[key]]
    stopifnot(before$convergence == 0, after$convergence == 0)
    differences <- vapply(X = fields, FUN = function(field) {
        x <- before[[field]]
        y <- after[[field]]
        stopifnot(length(x = x) > 0L, length(x = x) == length(x = y))
        max(abs(x = x - y))
    }, FUN.VALUE = 0)
    c(before_ms = before$ms[["fit"]], after_ms = after$ms[["fit"]],
      speedup = before$ms / after$ms, max_diff = differences)
})
results <- do.call(what = rbind, args = summary_table)
rownames(x = results) <- names(x = old)
print(x = results, digits = 4)
# Allow for differences in optimizer stopping points and finite differences
# of the score for standard errors. Timings are descriptive only.
limits <- c(coef = 1e-5, nll = 1e-7, se = 1e-5, prediction = 1e-5,
            objective = 1e-7, gradient = 1e-6)
for (field in fields)
    if (any(results[, paste0("max_diff.", field)] > limits[[field]]))
        stop("Check the differences for ", field)
