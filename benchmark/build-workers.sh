#!/bin/sh
# From the PR root, build a benchmark-only shared library in a fresh directory.
set -eu
dest=$1
rev=$2
mkdir "$dest"
git archive "$rev" src/test-nmmin.cpp src/normal-frailty.h src/c_optim.cpp inst/include | tar -x -C "$dest"
cp benchmark/workers.cpp "$dest/src/"
cd "$dest/src"
includes=$(Rscript --vanilla -e '
  packages <- find.package(package = c("Rcpp", "RcppArmadillo", "quadLik", "psqn"))
  cat(shQuote(string = paste0("-I", file.path(packages, "include"))))
')
export PKG_CPPFLAGS="-DSTRICT_R_HEADERS -DBOOST_NO_AUTO_PTR -I../inst/include $includes"
export PKG_LIBS="$(R CMD config LAPACK_LIBS) $(R CMD config BLAS_LIBS) $(R CMD config FLIBS) -pthread"
if [ "${3:-}" = count ]; then
  export PKG_CPPFLAGS="$PKG_CPPFLAGS -DCOUNT_ALLOCATIONS"
  export PKG_LIBS="$PKG_LIBS -Wl,--wrap=posix_memalign,--wrap=_Znwm"
fi
R CMD SHLIB workers.cpp c_optim.cpp
