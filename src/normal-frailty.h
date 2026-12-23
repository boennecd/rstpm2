#ifndef RSTPM2_NORMAL_FRAILTY_H
#define RSTPM2_NORMAL_FRAILTY_H

#include <limits>
#include <optional>
#include <variant>
#include <quadLik/gaussian/genz-keister-cache.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/likelihood.h>

namespace rstpm2 {

static int quadrature_integer(SEXP x, const char *name, int min_value, int max_value) {
  if (Rf_isNumeric(x) && TYPEOF(x) != LGLSXP && Rf_xlength(x) == 1) {
    double value = Rf_asReal(x);
    if (value >= min_value && value <= max_value && std::floor(value) == value)
      return static_cast<int>(value);
  }
  stop("Use a single integer from %d to %d for %s.", min_value, max_value, name);
}

static int hermite_order(SEXP order) {
  return quadrature_integer(order, "order", 3, std::numeric_limits<int>::max());
}

RcppExport SEXP frailty_rule(SEXP order) {
  BEGIN_RCPP
  auto rule = quadLik::gaussian::hermite_rule(hermite_order(order));
  NumericVector x(rule.n_nodes), w(rule.n_nodes);
  for (size_t i = 0; i < rule.n_nodes; ++i) {
    x[i] = rule.nodes[i] / std::sqrt(2.);
    w[i] = rule.weights[i] * std::sqrt(datum::pi);
  }
  return List::create(_["x"] = x, _["w"] = w);
  END_RCPP
}

// H and its first two derivatives with respect to the linear predictor.
// h = etaD * H'. Compute all three together without temporary design matrices.
struct Hazard {
  double H, first, second;
};

struct FrailtyLink {
  enum Type { PH, AO, Probit, AH } type = PH;
  double theta = 0;

  explicit FrailtyLink(const Link *link) {
    if (dynamic_cast<const ProbitLink *>(link)) type = Probit;
    if (dynamic_cast<const LogLink *>(link)) type = AH;
    if (dynamic_cast<const LogitLink *>(link)) theta = 1;
    if (auto ao = dynamic_cast<const ArandaOrdazLink *>(link)) theta = ao->thetaAO;
    if (theta != 0) type = AO;
  }

  Hazard operator()(double eta) const {
    if (type == AH) return {eta, 1, 0};
    if (type == Probit) {
      double H = -R::pnorm(-eta, 0, 1, true, true);
      double d = std::exp(R::dnorm(eta, 0, 1, true) + H);
      return {H, d, d * (d - eta)};
    }
    double v = std::exp(eta);
    if (type == PH) return {v, v, v};
    double denom = 1 + theta * v;
    return {std::log1p(theta * v) / theta, v / denom, v / denom / denom};
  }
};

// All clusters in an objective or gradient call share these predictors.
// For independent standard normals u, b = L u has the required covariance.
struct FrailtyPredictors {
  vec eta, etaD, eta0, eta1;
  double sd1, sd2 = 0, rho = 0, residual = 1;
  void update(const Stpm2 &m, const vec &beta) {
    auto fixed = beta.head(m.nbeta);
    eta = m.X * fixed;
    eta += m.offset;
    etaD = m.XD * fixed;
    if (m.delayed && !m.interval) {
      eta0 = m.X0 * fixed;
      eta0 += m.offset(m.which0);
    }
    if (m.interval) {
      eta1 = m.X1 * fixed;
      eta1 += m.offset;
    }
    sd1 = std::exp(.5 * beta[m.nbeta]);
    if (m.n - m.nbeta == 3) {
      rho = std::tanh(.5 * beta[m.nbeta + 1]);
      residual = 1 / std::cosh(.5 * beta[m.nbeta + 1]);
      sd2 = std::exp(.5 * beta[m.nbeta + 2]);
    }
  }
};

// Clusters use these buffers in sequence. Only the two-effect mode
// search uses BFGS. The scalar mode uses a bracketed root search.
struct FrailtyScratch {
  explicit FrailtyScratch(const Link *link) : family(link) {}
  const FrailtyLink family;
  vec dA, dB;
  double bfgs[PSQN::bfgs_n_wmem(2)];
};

class FrailtyCluster final : public quadLik::integrand {
  using Workspace = quadLik::simple_mem_stack<double>;
  const Stpm2 &m;
  const FrailtyPredictors &p;
  const mat &Z;
  const std::vector<int> &rows;
  const FrailtyLink &link;
  FrailtyScratch &scratch;
  const bool score, adaptive, entryOnly, recurrent;
  static constexpr double eps = 1e-16;

  // For a PH random intercept without background mortality, the cluster
  // log likelihood is A + D*b - B*exp(b). Sum its coefficients only once.
  bool collapsed = false;
  double A = 0, D = 0, B = 0;

  void collapse() {
    if (link.type != FrailtyLink::PH || m.interval || m.delayed || n_vars() != 1)
      return;
    for (int i : rows)
      if (Z(i,0) != 1 || m.bhazard[i] != 0 || p.etaD[i] <= eps) return;
    collapsed = true;
    if (score) {
      scratch.dA.zeros(m.nbeta);
      scratch.dB.zeros(m.nbeta);
    }
    for (int i : rows) {
      double event = m.wt[i]*m.event[i], hazard = m.wt[i]*std::exp(p.eta[i]);
      A += event*(p.eta[i] + std::log(p.etaD[i]));
      D += event;
      B += hazard;
      if (score)
        for (int k = 0; k < m.nbeta; ++k) {
          scratch.dA[k] += event*(m.X(i,k) + m.XD(i,k)/p.etaD[i]);
          scratch.dB[k] += hazard*m.X(i,k);
        }
    }
  }

  // Return log L. Derivatives for adaptation are in standard normal
  // coordinates. The optimizer needs derivatives in model coordinates.
  double conditional(const double *u, double *du, double *dbeta,
                     size_t stride, double *penalty) const {
    const double b1 = p.sd1 * u[0];
    if (collapsed) {
      double eb = std::exp(b1), slope = D - B*eb;
      if (du) du[0] = p.sd1*slope;
      if (dbeta) {
        for (int k = 0; k < m.nbeta; ++k)
          dbeta[k*stride] = scratch.dA[k] - scratch.dB[k]*eb;
        dbeta[m.nbeta*stride] = adaptive ? .5*(u[0]*u[0] - 1) : .5*b1*slope;
      }
      return A + D*b1 - B*eb;
    }
    const double b2 = n_vars() == 2 ? p.sd2 * (p.rho*u[0] + p.residual*u[1]) : 0;
    double ll = 0, g1 = 0, g2 = 0;
    for (int i : rows) {
      double z1 = Z(i, 0), z2 = n_vars() == 2 ? Z(i, 1) : 0;
      double shift = z1*b1 + z2*b2;
      double d = 0, dt = 0, d0 = 0, d1 = 0;
      if (!entryOnly) {
        const auto h = link(p.eta[i] + shift);
        double H = std::max(h.H, eps);
        double rate = h.first * p.etaD[i] + m.bhazard[i];
        double w = m.wt[i];
        int type = m.interval ? static_cast<int>(m.ttype[i]) :
          (m.event[i] ? ExactTime : RightCensored);
        if (type == LeftCensored) {
          ll += w * std::log(-std::expm1(-H));
          d = w * h.first / std::expm1(H);
        } else {
          ll -= w * H;
          d = -w * h.first;
          if (type == ExactTime) {
            ll += w * std::log(std::max(rate, eps));
            if (rate > eps) {
              d += w * h.second * p.etaD[i] / rate;
              dt = w * h.first / rate;
            }
          } else if (type == IntervalCensored) {
            auto upper = link(p.eta1[i] + shift);
            double diff = std::max(upper.H, eps) - H;
            ll += w * std::log(-std::expm1(-diff));
            double factor = w / std::expm1(diff);
            d -= factor * h.first;
            d1 = factor * upper.first;
          }
        }
        if (penalty && !m.interval) {
          if (rate < 0) *penalty += rate * rate;
          if (h.H < 0) *penalty += h.H * h.H;
          if (p.etaD[i] < eps) *penalty += p.etaD[i] * p.etaD[i];
        }
      }
      if ((entryOnly || recurrent) && m.delayed && !m.interval && std::isfinite(m.map0[i])) {
        int j = static_cast<int>(m.map0[i]);
        auto h = link(p.eta0[j] + shift);
        double weight = entryOnly ? -m.wt0[j] : m.wt0[j];
        ll += weight * std::max(h.H, eps);
        d0 = weight * h.first;
        if (penalty && h.H < 0) *penalty += .5 * h.H * h.H;
        if (dbeta)
          for (int k = 0; k < m.nbeta; ++k)
            dbeta[k*stride] += d0 * m.X0(j,k);
      }
      if (du || dbeta) {
        g1 += (d + d0 + d1) * z1;
        g2 += (d + d0 + d1) * z2;
      }
      if (dbeta && !entryOnly)
        for (int k = 0; k < m.nbeta; ++k) {
          dbeta[k*stride] += d*m.X(i,k) + dt*m.XD(i,k);
          if (d1 != 0) dbeta[k*stride] += d1*m.X1(i,k);
        }
    }
    if (du) {
      du[0] = p.sd1*g1 + p.sd2*p.rho*g2;
      if (n_vars() == 2) du[1] = p.sd2*p.residual*g2;
    }
    if (dbeta) {
      // Preserve the adaptive random-intercept normal density score.
      // For fixed nodes differentiate b = L u, including the correlation.
      dbeta[m.nbeta*stride] = adaptive && n_vars() == 1 ?
        .5*(u[0]*u[0] - 1) : .5*b1*g1;
      if (n_vars() == 2) {
        dbeta[(m.nbeta+1)*stride] = .5*g2*p.sd2*p.residual*
          (p.residual*u[0] - p.rho*u[1]);
        dbeta[(m.nbeta+2)*stride] = .5*b2*g2;
      }
    }
    return ll;
  }

public:
  mutable double penalty = 0, scale = -datum::inf;
  bool finding_scale = false;

  FrailtyCluster(const Stpm2 &model, const FrailtyPredictors &pred, const mat &design,
                 const std::vector<int> &index, bool gradient, bool adapt,
                 bool entry, bool rec, FrailtyScratch &buffers) :
    m(model), p(pred), Z(design), rows(index), link(buffers.family), scratch(buffers),
    score(gradient), adaptive(adapt), entryOnly(entry), recurrent(rec) { collapse(); }

  size_t n_vars() const override { return Z.n_cols; }
  size_t n_out() const override { return score ? 1 + m.n : 1; }

  double log_integrand(const double *u, Workspace &) const override {
    return conditional(u, nullptr, nullptr, 0, nullptr);
  }
  double log_integrand_grad(const double *u, double *g, Workspace &) const override {
    return conditional(u, g, nullptr, 0, nullptr);
  }
  void log_integrand_hess(const double *u, double *h, Workspace &mem) const override {
    if (collapsed) {
      h[0] = -p.sd1*p.sd1*B*std::exp(p.sd1*u[0]);
      return;
    }
    double x[2], plus[2], minus[2];
    std::copy_n(u, n_vars(), x);
    for (size_t j = 0; j < n_vars(); ++j) {
      const double step = 1e-5 * (1 + std::abs(u[j]));
      x[j] = u[j] + step;
      log_integrand_grad(x, plus, mem);
      x[j] = u[j] - step;
      log_integrand_grad(x, minus, mem);
      x[j] = u[j];
      for (size_t k = 0; k < n_vars(); ++k)
        h[k+j*n_vars()] = (plus[k] - minus[k]) / (2*step);
    }
    if (n_vars() == 2) h[1] = h[2] = .5*(h[1] + h[2]);
  }

  vec centre;
  mat root;

  // quadLik supplies the negative log posterior and its derivatives, including
  // the standard normal prior. A scalar score root also works near a flat mode
  // where a function-value line search can fall back to fixed quadrature.
  bool adapt(Workspace &mem) {
    quadLik::gaussian::adaptive_problem::mode_problem mode(*this, mem);
    centre.zeros(n_vars());
    if (n_vars() == 1) {
      auto slope = [&](double x) {
        double g;
        mode.grad(&x, &g);
        return g;
      };
      double bound = 1;
      while (bound < 128 && (slope(-bound) > 0 || slope(bound) < 0))
        bound *= 2;
      if (!(slope(-bound) <= 0 && slope(bound) >= 0)) return false;
      auto result = R_zeroin2_functor(-bound, bound, slope, 1e-10);
      if (std::get<2>(result) < 0) return false;
      centre[0] = std::get<0>(result);
    } else {
      PSQN::bfgs(mode, centre.memptr(), scratch.bfgs, 1e-6, 100, 1e-4, .1);
      // Refine the mode and verify stationarity even if the line search
      // stopped because changes in the log likelihood rounded to zero.
      mat h(2,2);
      vec g(2), delta;
      for (int i = 0; ; ++i) {
        mode.grad(centre.memptr(), g.memptr());
        if (!g.is_finite() || i == 10) return false;
        if (norm(g, "inf") < 1e-9) break;
        mode.hess(centre.memptr(), h.memptr());
        if (!solve(delta, h, g, solve_opts::no_approx)) return false;
        centre -= delta;
      }
    }
    if (n_vars() == 1) {
      double precision;
      mode.hess(centre.memptr(), &precision);
      if (!(precision > 0) || !std::isfinite(precision)) return false;
      root.set_size(1,1);
      root[0] = 1/std::sqrt(precision);
      return true;
    }
    mat precision(n_vars(), n_vars()), cov;
    mode.hess(centre.memptr(), precision.memptr());
    if (!inv_sympd(cov, precision) || !chol(root, cov, "lower")) return false;
    return true;
  }

  void eval(const double *points, size_t count, double *out, Workspace &) const override {
    if (score) std::fill_n(out + count, count*m.n, 0.);
    double log_root[2]{};
    if (adaptive)
      for (size_t j = 0; j < n_vars(); ++j) log_root[j] = std::log(root(j,j));
    for (size_t i = 0; i < count; ++i) {
      double u[2] = {points[i], n_vars() == 2 ? points[i+count] : 0};
      double correction = 0;
      if (adaptive) {
        // Apply the Jacobian and normal density ratio in log space before
        // scaling, so a large likelihood cannot overflow a small weight.
        for (int j = static_cast<int>(n_vars()) - 1; j >= 0; --j) {
          double x = u[j];
          u[j] = centre[j] + root(j,j)*x;
          if (j == 1) u[j] += root(1,0)*u[0];
          correction += log_root[j] + .5*(x*x - u[j]*u[j]);
        }
      }
      out[i] = conditional(u, nullptr, score && !finding_scale ? out + i + count : nullptr,
                           count, finding_scale ? nullptr : &penalty)
        + correction;
    }
    // A common log scale cancels from the score and avoids underflow
    // when multiplying many small probabilities within a cluster.
    if (finding_scale || scale == -datum::inf)
      scale = std::max(scale, *std::max_element(out, out + count));
    if (finding_scale) {
      std::fill_n(out, count, 0.);
      return;
    }
    for (size_t i = 0; i < count; ++i) {
      out[i] = std::exp(out[i] - scale);
      for (size_t j = 1; j < n_out(); ++j)
        out[i+j*count] = out[i] == 0 ? 0 : out[i+j*count] * out[i];
    }
  }
};

template<class Base>
class NormalSharedFrailty : public Base {
  using This = NormalSharedFrailty<Base>;
  using Workspace = quadLik::simple_mem_stack<double>;
  std::map<int, std::vector<int>> clusters;
  mat Z;
  bool adaptive, recurrent;
  static constexpr size_t batch = 1024;
  using Sparse = std::shared_ptr<const quadLik::gaussian::genz_keister_grid>;
  using Hermite = quadLik::gaussian::prepared_hermite;
  std::variant<Sparse, Hermite> quadrature;
  // Workers must own separate model instances, including the grid cache.
  Workspace workspace;
  FrailtyScratch scratch;
  FrailtyPredictors pred;
  vec grid_beta;
  struct ScalarGrid { double centre, width; };
  std::vector<ScalarGrid> grid;

  vec evaluate(const vec &beta, bool score) {
    pred.update(*this, beta);
    // Hold physical nodes fixed for the density-score Hessian, as in
    // the original scalar adaptive fit. Reuse the same grid when BFGS
    // requests a gradient immediately after evaluating the objective.
    bool scalar = adaptive && Z.n_cols == 1;
    const auto &anchor = this->bfgs.hessian_at;
    const vec &at = scalar && !anchor.empty() ? anchor : beta;
    if (scalar && (grid_beta.empty() || !all(grid_beta == at))) {
      grid.clear();
      grid_beta = at;
    }
    std::optional<FrailtyPredictors> base;
    if (scalar && !anchor.empty() && grid.empty()) base.emplace().update(*this, anchor);
    size_t index = 0;
    const auto *sparse = std::get_if<Sparse>(&quadrature);
    vec total(score ? this->n + 1 : 1, fill::zeros);
    vec value(total.n_elem);
    for (const auto &cluster : clusters) {
      // For delayed entry condition on cluster survival to entry.
      // Recurrent events instead use a conditional hazard increment.
      int terms = this->delayed && !recurrent && !this->interval ? 2 : 1;
      for (int entry = 0; entry < terms; ++entry) {
        FrailtyCluster f(*this, pred, Z, cluster.second, score, adaptive, entry, recurrent, scratch);
        if (scalar && index < grid.size()) {
          f.centre.set_size(1);
          f.root.set_size(1,1);
          f.centre[0] = grid[index].centre / pred.sd1;
          f.root[0] = grid[index].width / pred.sd1;
        } else if (base) {
          // A Hessian can be requested without a preceding objective call.
          FrailtyCluster ref(*this, *base, Z, cluster.second, false, true, entry, recurrent, scratch);
          if (!ref.adapt(workspace)) stop("Frailty mode did not converge");
          f.centre = ref.centre * (base->sd1 / pred.sd1);
          f.root = ref.root * (base->sd1 / pred.sd1);
        } else if (adaptive && !f.adapt(workspace)) {
          total.fill(datum::inf);
          return total;
        }
        if (scalar && index == grid.size())
          grid.push_back({f.centre[0]*pred.sd1, f.root[0]*pred.sd1});
        ++index;
        if (sparse) {
          // Even the largest supported 2D sparse grid fits in a single batch.
          quadLik::integrate(value.memptr(), **sparse, f, workspace);
        } else {
          const auto &rule = std::get<Hermite>(quadrature);
          // Find one scale across all batches of a large tensor grid.
          if (Z.n_cols == 2 && rule.n_nodes*rule.n_nodes >= batch) {
            f.finding_scale = true;
            quadLik::integrate(value.memptr(), rule, f, workspace, batch);
            f.finding_scale = false;
          }
          quadLik::integrate(value.memptr(), rule, f, workspace, batch);
        }
        // The optimizer can try invalid parameters during a line search.
        if (!(value[0] > 0) || !value.is_finite() || !std::isfinite(f.scale)) {
          total.fill(datum::inf);
          return total;
        }
        quadLik::log_likelihood(value.memptr(), value.n_elem, this->n);
        value[0] += f.scale;
        if (entry) total += value;
        else total -= value;
        total[0] += this->kappa * f.penalty;
      }
    }
    return total;
  }

  // Empirical Bayes summaries are on the original random-effect scale.
  SEXP posterior(bool variance) {
    pred.update(*this, as<vec>(this->bfgs.coef));
    mat L(Z.n_cols, Z.n_cols, fill::zeros);
    L(0,0) = pred.sd1;
    if (Z.n_cols == 2) {
      L(1,0) = pred.sd2 * pred.rho;
      L(1,1) = pred.sd2 * pred.residual;
    }
    std::map<int, double> scalar;
    std::map<int, vec> modes;
    std::map<int, mat> roots;
    for (const auto &cluster : clusters) {
      FrailtyCluster f(*this, pred, Z, cluster.second, false, true, false, recurrent, scratch);
      if (!f.adapt(workspace)) stop("Frailty mode did not converge");
      if (variance) {
        mat factor = L*f.root;
        mat covariance = factor*factor.t();
        if (Z.n_cols == 1) scalar[cluster.first] = covariance(0,0);
        else roots[cluster.first] = chol(covariance);
      } else {
        if (Z.n_cols == 1) scalar[cluster.first] = pred.sd1*f.centre[0];
        else modes[cluster.first] = L*f.centre;
      }
    }
    if (Z.n_cols == 1) return wrap(scalar);
    return variance ? wrap(roots) : wrap(modes);
  }

public:
  NormalSharedFrailty(SEXP sexp) : Base(sexp), scratch(this->link) {
    List args(sexp);
    IntegerVector cluster = args["cluster"];
    for (int i = 0; i < cluster.size(); ++i) clusters[cluster[i]].push_back(i);
    if (Rf_isMatrix(args["Z"])) Z = as<mat>(args["Z"]);
    else Z = as<vec>(args["Z"]);
    adaptive = as<bool>(args["adaptive"]);
    recurrent = as<bool>(args["recurrent"]);
    this->nbeta = this->n - (Z.n_cols == 2 ? 3 : 1);
    if (cluster.size() != this->N || Z.n_cols < 1 || Z.n_cols > 2 || Z.n_rows != this->X.n_rows ||
        this->nbeta != static_cast<int>(this->X.n_cols))
      stop("Invalid frailty design or parameter count");

    // Older fits have no rule tag and may only have Hermite nodes and weights.
    auto optional_arg = [&](const char *name) -> SEXP {
      if (!args.containsElementNamed(name)) return R_NilValue;
      return args[name];
    };
    SEXP level = optional_arg("genz.level");
    std::string method;
    if (args.containsElementNamed("frailty.rule")) {
      SEXP tag = args["frailty.rule"];
      if (TYPEOF(tag) != STRSXP || Rf_xlength(tag) != 1 || STRING_ELT(tag, 0) == NA_STRING)
        stop("Invalid frailty.rule");
      method = as<std::string>(tag);
    } else {
      method = Rf_isNull(level) ? "gauss-hermite" : "genz-keister";
    }
    if (method == "genz-keister") {
      int k = quadrature_integer(level, "genz.level", 2, 16);
      quadrature.emplace<Sparse>(quadLik::gaussian::cached_genz_keister(Z.n_cols, k, batch));
    } else if (method == "gauss-hermite") {
      if (!Rf_isNull(level)) stop("genz.level conflicts with the Gauss-Hermite frailty.rule");
      SEXP n = optional_arg("order");
      int order = Rf_isNull(n) ? Rf_length(args["gauss_x"]) : hermite_order(n);
      quadrature.emplace<Hermite>(quadLik::gaussian::hermite_rule(order));
    } else {
      stop("Unknown frailty.rule");
    }
  }
  double objective(const vec &beta) { return evaluate(beta, false)[0]; }
  vec gradient(const vec &beta) { return evaluate(beta, true).tail(this->n); }
  bool feasible(vec beta) { return Base::feasible(beta.head(this->nbeta)); }
  SEXP return_modes() { return posterior(false); }
  SEXP return_variances() { return posterior(true); }
  vec getli(vec beta) { return vec(1, fill::zeros); }
  mat getgradli(vec beta) { return mat(1, 1, fill::zeros); }
  OPTIM_FUNCTIONS;
};

} // namespace rstpm2
#endif
