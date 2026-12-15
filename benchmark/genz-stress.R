# Use the original random-intercept samples to check high frailty variance.
library(package = rstpm2)
source(file = "benchmark/data.R")
source(file = "benchmark/reference.R")
paths <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = paths) == 1L)

measure <- function(dat) {
    anchor <- stpm2(formula = Surv(time = y, event = event) ~ x + cluster(id),
                    data = dat, df = 3, RandDist = "LogN", control = list(order = 15))
    stopifnot(anchor@details$convergence == 0)
    a <- anchor@args
    a$return_type <- "objective"
    a$init <- coef(object = anchor)
    a$init[length(x = a$init)] <- log(x = 4)
    target <- intercept_reference(a = a, beta = a$init,
                                  breaks = c(-Inf, -4, 0, 4, Inf), tol = 1e-12)
    check <- intercept_reference(a = a, beta = a$init, breaks = c(-Inf, -2, 2, Inf),
                                 tol = 1e-10)
    stopifnot(max(abs(x = check - target)) < 1e-9)
    # Compare rules with the same number of evaluations per cluster.
    rows <- expand.grid(index = 1:4, rule = c("GH", "GK"), adaptive = c(TRUE, FALSE),
                        stringsAsFactors = FALSE)
    rows$n <- nrow(x = dat)
    rows$points <- c(9, 17, 19, 31)[rows$index]
    rows$setting <- ifelse(test = rows$rule == "GK", yes = c(5, 9, 10, 16)[rows$index],
                           no = rows$points)
    rows$ll_error <- vapply(X = seq_len(length.out = nrow(x = rows)), FUN.VALUE = 0,
                            FUN = function(i) {
        part <- a
        part$adaptive <- rows$adaptive[i]
        if (rows$rule[i] == "GK") {
            part$frailty.rule <- "genz-keister"
            part$genz.level <- rows$setting[i]
        } else {
            part$order <- rows$setting[i]
        }
        abs(x = .Call("model_output", part, PACKAGE = "rstpm2") + sum(target))
    })
    rows[, c("n", "adaptive", "rule", "setting", "points", "ll_error")]
}

results <- rbind(measure(dat = sample_data(groups = 200, size = 2, censor = FALSE)),
                 measure(dat = sample_data(groups = 300, size = 8, censor = TRUE)))
cat("Random-intercept stress test at variance 4, absolute log-likelihood errors\n")
print(x = results, digits = 5, row.names = FALSE)
write.csv(x = results, file = paths[1], row.names = FALSE)
stopifnot(all(is.finite(x = results$ll_error)))
cat("Stress test saved in", paths[1], "\n")
