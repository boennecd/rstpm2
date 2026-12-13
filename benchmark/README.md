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
