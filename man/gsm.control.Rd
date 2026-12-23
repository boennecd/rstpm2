\name{gsm.control}
\alias{gsm.control}
\title{
Defaults for the gsm call
}
\description{
Set useful default and allow changes for the gsm call. This is meant to
make the gsm call simpler.
}
\usage{
gsm.control(parscale = 1, maxit = 300, optimiser = c("BFGS", "NelderMead"), trace = 0,
            nodes = 9, adaptive = TRUE, kappa.init = 1, maxkappa = 1000,
            suppressWarnings.coxph.frailty = TRUE, robust_initial = FALSE, bhazinit = 0.1,
            eps.init = 1e-5, use.gr = TRUE, penalty = c("logH", "h"), outer_optim = 1,
            reltol.search = 1e-10, reltol.final = 1e-10, reltol.outer = 1e-05,
            criterion = c("GCV", "BIC"), old.init=FALSE, order = nodes,
            genz.level = NULL)
}
%- maybe also 'usage' for other objects documented here.
\arguments{
  \item{parscale}{
numeric vector or scalar for the scaling of the parameter values;
default 1
}
  \item{maxit}{
integer for the maximum number of iterations for the optimisation process
}
  \item{optimiser}{
which optimiser to use for the outer optimisation
}
  \item{trace}{
integer indicating the trace level for each optimiser
}
  \item{nodes}{Number of Gauss-Hermite nodes per random effect. The default is 9.}
  \item{order}{Another name for \code{nodes}. Use an integer of 3 or more.
    If you supply both arguments, use the same value.
    For example, \code{control = list(order = 15)} uses 15 nodes for one
    random effect and 225 nodes for two. If you also supply
    \code{genz.level}, \code{order} affects only marginal predictions.}
  \item{genz.level}{Use a Genz-Keister sparse grid from \pkg{quadLik}
    for the likelihood of normal random effects. The default, \code{NULL},
    uses Gauss-Hermite quadrature. Supply an integer from 2 to 16.
    Level 1 has only the origin and cannot estimate a variance with fixed nodes.
    A level specifies a grid, not the number of nodes. For example,
    \code{control = list(genz.level = 16)} uses 31 points for one random
    effect and 285 points for two. The \code{adaptive} setting applies to
    both methods.

    For a single prediction, the random effects enter through one normally
    distributed linear combination. Marginal predictions therefore use
    one-dimensional Gauss-Hermite quadrature with positive weights even
    when the fit uses a sparse grid. For example,
    \code{control = list(genz.level = 16, order = 15)} fits the model at
    level 16 and uses 15 Gauss-Hermite nodes for marginal predictions.

    Sparse grids can have negative weights. This can give a nonpositive
    cluster likelihood. Compare estimates with Gauss-Hermite quadrature at
    a sufficiently high order. A higher level can give the same grid or a
    less accurate estimate.}
  \item{adaptive}{If \code{TRUE}, center and scale the quadrature rule
    for each cluster. If \code{FALSE}, use fixed nodes. Check that the
    estimates are stable when you change the order or level.}
  \item{kappa.init}{
initial value for the quadratic penalty for inequality constraints
}
  \item{eps.init}{
initial value for epsilon
}
  \item{maxkappa}{
double float value for the maximum value of the weight
  used in the constraint.
}
  \item{suppressWarnings.coxph.frailty}{
logical
}
  \item{robust_initial}{
Not currently documented.
}
  \item{bhazinit}{
Not currently documented.
}
  \item{use.gr}{
Logical for whether to use gradients.
}
  \item{penalty}{
Not currently documented.
}
  \item{outer_optim}{
Not currently documented.
}
  \item{reltol.search}{
Relative tolerance. Not currently documented.
}
  \item{reltol.final}{
Relative tolerance. Not currently documented.
}
  \item{reltol.outer}{
Relative tolerance. Not currently documented.
}
  \item{criterion}{
Not currently documented.
}
  \item{old.init}{
Use the initial values from version 1.6.8 and earlier, which uses the
Shat_old function.
}
}
%% \details{
%% }
%% \value{
%% %%  ~Describe the value returned
%% %%  If it is a LIST, use
%% %%  \item{comp1 }{Description of 'comp1'}
%% %%  \item{comp2 }{Description of 'comp2'}
%% %% ...
%% }
%% \references{
%% %% ~put references to the literature/web site here ~
%% }
%% \author{
%% %%  ~~who you are~~
%% }
%% \note{
%% %%  ~~further notes~~
%% }

%% ~Make other sections like Warning with \section{Warning }{....} ~

%% \seealso{
%% %% ~~objects to See Also as \code{\link{help}}, ~~~
%% }
%% \examples{
%% }
% Add one or more standard keywords, see file 'KEYWORDS' in the
% R documentation directory.
%% \keyword{ ~kwd1 }% use one of  RShowDoc("KEYWORDS")
%% \keyword{ ~kwd2 }% __ONLY ONE__ keyword per line
