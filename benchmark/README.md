# Gauss-Hermite quadrature for normal frailties

Compare two installed packages in separate R processes. Use the same R,
compiler flags, BLAS and package dependencies for both builds. Install the
dependencies from DESCRIPTION first, including quadLik and psqn. The baseline
also needs fastGHQuad. From the feature checkout, run the following commands
on Linux or macOS.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
mkdir "$tmp/old" "$tmp/new"
git worktree add --detach "$tmp/upstream" 7cff4d9243bd0544070bd5b9702df875aa39905f
R CMD INSTALL --preclean -l "$tmp/old" "$tmp/upstream"
R CMD INSTALL --preclean -l "$tmp/new" .
R_LIBS="$tmp/old" Rscript benchmark/frailty.R "$tmp/old.rds"
R_LIBS="$tmp/new" Rscript benchmark/frailty.R "$tmp/new.rds" "$tmp/old.rds"
Rscript benchmark/compare.R "$tmp/old.rds" "$tmp/new.rds"
```

The script uses the random-intercept example in `test_base.R` and a larger
sample with independent right censoring. Each fit includes model setup, Cox
initialization, optimization and the Hessian. The separate objective and
gradient timings use the same coefficient vector from the upstream fit.
Each time is the median of seven measurements after warm-up. A measurement
includes one fit, 30 objective calls or 20 gradient calls. The table gives
milliseconds per call. Speedup is the upstream time divided by the new time.

## Results

Debian 13 on x86-64, R 4.5.0, GCC 14.2 with `-O3`, Debian reference BLAS
3.12.1, one thread, quadLik 0.1.0 at fbbc97c, psqn 0.3.2 and fastGHQuad 1.0.1.
Times vary with the hardware and the cost of model initialization.

| Clusters × size | Rule | Order | Fit before (ms) | Fit after (ms) | Fit speedup | Objective speedup | Gradient speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| 200 × 2 | Fixed | 9 | 63 | 46 | 1.37× | 4.00× | 5.33× |
| 200 × 2 | Fixed | 15 | 81 | 51 | 1.59× | 5.00× | 9.00× |
| 200 × 2 | Adaptive | 9 | 214 | 57 | 3.75× | 8.86× | 17.75× |
| 200 × 2 | Adaptive | 15 | 205 | 57 | 3.60× | 10.14× | 16.17× |
| 200 × 2 | Adaptive | 41 | 345 | 64 | 5.39× | 9.18× | 20.80× |
| 300 × 8 | Fixed | 9 | 543 | 447 | 1.21× | 4.29× | 10.83× |
| 300 × 8 | Fixed | 15 | 609 | 451 | 1.35× | 4.78× | 14.43× |
| 300 × 8 | Adaptive | 9 | 795 | 462 | 1.72× | 11.33× | 17.60× |
| 300 × 8 | Adaptive | 15 | 863 | 472 | 1.83× | 10.87× | 22.55× |
| 300 × 8 | Adaptive | 41 | 1296 | 483 | 2.68× | 11.32× | 30.06× |

All ten fits returned convergence code 0 in both versions. The following
values are the largest absolute differences over all runs and components.
The gradient and objective comparisons use identical parameters. The other
comparisons use each version's own estimates.

| Quantity | Fixed | Adaptive |
|---|---:|---:|
| Coefficients, including log variance | 3.91e-14 | 1.75e-9 |
| Fitted log likelihood | 6.82e-13 | 2.46e-11 |
| Standard errors | 9.32e-7 | 1.46e-6 |
| Marginal survival probabilities | 1.22e-15 | 8.33e-10 |
| Objective | 2.27e-13 | 1.47e-11 |
| Gradient | 1.35e-13 | 2.23e-10 |

These comparisons measure agreement at the same quadrature order. Increase
the order to check accuracy for a specific model. Two random effects and
non-recurrent delayed entry have separate reference tests in
`tests/testthat/test_frailty_quadrature.R`. Upstream rejects the former and
uses the wrong sign for the adaptive entry term in the latter.

## Accuracy against independent integration

From the same directory, use the saved upstream fits for both versions.

```sh
R_LIBS="$tmp/old" Rscript benchmark/accuracy.R "$tmp/old.rds" "$tmp/ref-old.rds"
R_LIBS="$tmp/new" Rscript benchmark/accuracy.R "$tmp/old.rds" "$tmp/ref-new.rds" "$tmp/ref-old.rds"
```

For each sample, hold the parameters at the upstream order-15 adaptive fit.
Repeat with the random-intercept variance set to 4. For each cluster, use
R's adaptive Gauss-Kronrod integration over the real line to integrate the
conditional likelihood times the normal density. Changing the integration
subintervals and tightening the tolerances from 1e-10 to 1e-12 changed the
total reference log likelihood by at most 2.28e-13.

The table gives the largest absolute error across the four parameter and
sample combinations. Both versions give the same errors at the precision
shown. The last column checks the worst cluster separately to detect errors
that cancel in the total.

| Nodes | Fixed log likelihood | Adaptive log likelihood | Adaptive cluster log likelihood |
|---:|---:|---:|---:|
| 3 | 300 | 5.29 | 0.0342 |
| 5 | 194 | 0.818 | 0.00708 |
| 9 | 80.2 | 0.00736 | 0.000527 |
| 15 | 25.3 | 0.000672 | 0.0000324 |
| 25 | 4.58 | 6.33e-6 | 1.29e-6 |
| 41 | 1.78 | 4.02e-9 | 1.03e-8 |
| 63 | 0.770 | 1.11e-10 | 1.28e-10 |

Across the 56 comparisons, the change in absolute log-likelihood error
ranged from -4.46e-9 to +7.72e-10. The largest increase in the worst
cluster error was 3.40e-10. The script stops if either error increases by
more than 1e-7. The largest fixed-rule errors occur at variance 4 with
clusters of eight. At the fitted variance on that sample, the 9-node
fixed error was 2.20 and the 9-node adaptive error was 0.00167.

## Compare Genz-Keister with Gauss-Hermite

From the repository root in a fresh checkout, run the following command
in Bash or zsh on Linux or macOS with Git, R 4.4 or newer and the tools
needed to compile R packages.

```sh
bash benchmark/run-genz.sh
```

The script installs missing dependencies from CRAN, builds quadLik at
`fbbc97c` and installs the checkout into a temporary R library. It prints
the directory containing `genz.csv` and `stress.csv`. If you already have
the PR installed, run the two scripts directly.

```sh
Rscript --vanilla benchmark/genz.R genz.csv
Rscript --vanilla benchmark/genz-stress.R stress.csv
```

For normal frailty models, use `control = list(genz.level = 16)` to select
an adaptive Genz-Keister grid. Add `adaptive = FALSE` to the list for a
fixed grid. Omit `genz.level` for Gauss-Hermite. The `setting` column gives
the level for GK and the order for GH. Compare the total number of points
per cluster in `points`. Levels can share nodes and weights.

### Timings and fitted estimates

The benchmark fits a random intercept and then a correlated intercept
and slope on the same right-censored sample of 60 clusters of five.
Each row reports median milliseconds per full fit over seven repetitions
after warm-up. The script shuffles the order each round and checks that
all fits converge.

For each model, hold the coefficients at the adaptive order-31 GH fit.
Evaluate the conditional likelihood directly in R with the package's
Fortran normal rule, using 101 points per dimension. Check the reference
against 81 points per dimension. The columns `ll_error` and `cluster_error`
give absolute error in total log likelihood and the largest absolute
error for a cluster. The column `score_diff` compares gradients at those
same coefficients with the adaptive order-31 gradient. The columns
`coef_diff` and `se_diff` compare the estimates and standard errors from
each fit with the order-31 fit. All differences use the largest absolute
component. Numerical checks apply to this sample. Timings are descriptive.

### High frailty variance

The stress test uses both random-intercept samples from the upstream
benchmark. It fits each with adaptive order-15 GH on the PR, fixes the
variance at 4 and holds all other coefficients constant. It compares
the rules at equal point counts against independent Gauss-Kronrod
integration. On Linux, adaptive GK level 16 gave absolute log-likelihood
errors of 0.0442 and 0.00817. Adaptive GH with the same 31 points gave
8.32e-8 and 3.81e-8. GK level 10 was more accurate than level 16 on both
samples. Check accuracy at the intended parameters before selecting a rule.

## Allocation and thread scaling

The package runs the frailty cluster loop serially. This benchmark measures
throughput when independent native models run at the same time. Use the
supplied proportional hazards data and thread-safe BLAS and LAPACK with
internal threading disabled. All R calls run on the main thread.

During optimization, the model reuses its buffers across objective and
gradient evaluations. Calling `model@minuslogl()` separately from R builds a
new native model each time. The worker timings exclude that setup cost.
The full fits and separate R calls in `benchmark/frailty.R` include it.

From the PR checkout, use R with the dependencies in DESCRIPTION installed.
The allocation counters require 64-bit Linux, GNU ld and an Armadillo build
that uses `posix_memalign`. The timing builds omit the counters. On macOS,
skip the three lines that use the count builds. Set `WORKERS=1,2,4,8` to include eight threads
if the computer has enough cores.

```bash
bash -s <<'RSTPM2_WORKERS'
set -eu
d=$(mktemp -d)
echo "Results in $d"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export R_LIBS="$d/lib${R_LIBS:+:$R_LIBS}"
mkdir "$d/lib" "$d/source"
git archive HEAD | tar -x -C "$d/source"
R CMD INSTALL -l "$d/lib" "$d/source"
before=ffa78d8bdd76428335847968121b61215a16251c
sh benchmark/build-workers.sh "$d/old-count" "$before" count
sh benchmark/build-workers.sh "$d/new-count" HEAD count
ROUNDS=1 Rscript --vanilla benchmark/workers.R "$d/old-count" "$d/new-count" "$d/count.csv"
sh benchmark/build-workers.sh "$d/old" "$before"
sh benchmark/build-workers.sh "$d/new" HEAD
ROUNDS=20 Rscript --vanilla benchmark/workers.R "$d/old" "$d/new" "$d/time.csv"
RSTPM2_WORKERS
```

Each worker owns its model, adaptive grid and quadLik workspace. A pair
evaluates the negative log likelihood and its gradient at the same
coefficients. The next pair changes the intercept to refresh the grid.
Each model has 60 clusters of five observations. The wide model adds 17
fixed effects with zero coefficients to exercise the derivative buffers.

* In `count.csv`, read `before_alloc` and `after_alloc`. The counters wrap
  calls to scalar C++ `operator new` and `posix_memalign` from the benchmark
  shared library. Counts are per pair after warm-up on one model, independent
  of thread count. They exclude setup, R, BLAS and LAPACK internals.
* In `time.csv`, `before` and `after` report aggregate pairs per second at
  the median elapsed time. The `speedup` column gives the median of the
  paired elapsed time ratios (before divided by after). The build that
  runs first alternates each round. The `iqr` column gives the interquartile
  range of the ratios. The timer starts after all workers
  warm up and stops when the last thread joins. The files with the extra
  `.rds` suffix contain the elapsed times in seconds for each round.
* For both coefficient vectors, every worker must reproduce the serial
  objective and all gradient elements exactly. The script also compares
  these values between revisions.
