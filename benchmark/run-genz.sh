#!/usr/bin/env bash
# Run from a fresh checkout. Keep all installations and results under mktemp.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=$(mktemp -d)
echo "Benchmark directory: $d"
mkdir "$d/lib"
export R_LIBS="$d/lib"

git clone -q --no-checkout https://github.com/boennecd/quadLik.git "$d/quadLik"
git -C "$d/quadLik" checkout -q --detach fbbc97ce68c49de81763d4675f26a8480fecfdb7

Rscript --vanilla - <<'RS'
stopifnot(getRversion() >= "4.4.0")
need <- c(Rcpp = "0.10.2", RcppArmadillo = "0", psqn = "0.3.2", testthat = "3.0.0",
          survival = "0", mgcv = "0", bbmle = "1.0.20", mvtnorm = "0", numDeriv = "0")
packages <- names(x = need)
missing <- packages[vapply(X = packages, FUN.VALUE = FALSE, FUN = function(p)
    !nzchar(x = system.file(package = p)) || packageVersion(pkg = p) < need[[p]])]
if (length(x = missing))
    install.packages(pkgs = missing, lib = Sys.getenv(x = "R_LIBS"),
                     repos = "https://cloud.r-project.org")
RS

R CMD INSTALL -l "$d/lib" "$d/quadLik/quadLik"
R CMD INSTALL --preclean -l "$d/lib" .
Rscript --vanilla benchmark/genz.R "$d/genz.csv"
Rscript --vanilla benchmark/genz-stress.R "$d/stress.csv"
