// Build only in the benchmark directory. Exercise the package's actual
// objective and gradient without calling the R API from worker threads.
#include "test-nmmin.cpp"
#include <chrono>
#include <thread>
#include <atomic>
#include <exception>

#ifdef COUNT_ALLOCATIONS
// GNU ld wraps allocation sites in this shared object, excluding R and BLAS.
static thread_local size_t aligned_calls = 0, new_calls = 0;
extern "C" int __real_posix_memalign(void **, size_t, size_t);
extern "C" int __wrap_posix_memalign(void **ptr, size_t align, size_t bytes) {
  ++aligned_calls;
  return __real_posix_memalign(ptr, align, bytes);
}
extern "C" void *__real__Znwm(size_t);
extern "C" void *__wrap__Znwm(size_t bytes) {
  ++new_calls;
  return __real__Znwm(bytes);
}
#endif

using Model = rstpm2::NormalSharedFrailty<rstpm2::Stpm2>;
using Clock = std::chrono::steady_clock;

struct Worker {
  Model model;
  arma::vec beta[2], score[2];
  double objective[2];
  std::exception_ptr error;

  Worker(SEXP args, const arma::vec &b) : model(args), beta{b, b} {
    beta[1][0] += 1e-4; // Refresh the adaptive grid between pairs.
  }
  void run(int pairs) {
    for (int i = 0; i < pairs; ++i) {
      int j = i % 2;
      objective[j] = model.objective(beta[j]);
      score[j] = model.gradient(beta[j]);
    }
  }
};

RcppExport SEXP time_workers(SEXP args, SEXP par, SEXP count, SEXP iterations) {
  BEGIN_RCPP
  const auto b = Rcpp::as<arma::vec>(par);
  const int n = Rcpp::as<int>(count), pairs = Rcpp::as<int>(iterations);
  Rcpp::List input(args);
  if (Rcpp::as<std::string>(input["link"]) != "PH" || n < 1 || pairs < 2 || pairs % 2)
    Rcpp::stop("Use PH, positive worker counts and even numbers of pairs");
  std::vector<std::unique_ptr<Worker>> workers;
  for (int i = 0; i < n; ++i)
    workers.emplace_back(new Worker(args, b));
  auto &ref = *workers.front();
  ref.run(2);
  Rcpp::NumericMatrix result(b.n_elem + 1, 2);
  for (int j = 0; j < 2; ++j) {
    result(0,j) = ref.objective[j];
    std::copy_n(ref.score[j].begin(), b.n_elem, result.begin() + 1 + j*result.nrow());
  }
  double aligned = NA_REAL, news = NA_REAL;
#ifdef COUNT_ALLOCATIONS
  aligned_calls = new_calls = 0;
  ref.run(2);
  aligned = aligned_calls / 2.;
  news = new_calls / 2.;
#endif
  std::vector<std::thread> threads;
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  try {
    for (auto &worker : workers) {
      threads.emplace_back([&, w = worker.get()] {
        try {
          w->run(2);
          ++ready;
          while (!start.load()) std::this_thread::yield();
          w->run(pairs);
        } catch (...) {
          w->error = std::current_exception();
          if (!start.load()) ++ready;
        }
      });
    }
  } catch (...) {
    start = true;
    for (auto &t : threads) t.join();
    throw;
  }
  while (ready.load() < n) std::this_thread::yield();
  auto before = Clock::now();
  start = true;
  for (auto &t : threads) t.join();
  double elapsed = std::chrono::duration<double>(Clock::now() - before).count();
  for (auto &w : workers) {
    if (w->error) std::rethrow_exception(w->error);
    for (int j = 0; j < 2; ++j) {
      if (!std::isfinite(w->objective[j]) || result(0,j) != w->objective[j] ||
          !w->score[j].is_finite() ||
          !std::equal(w->score[j].begin(), w->score[j].end(), result.begin() + 1 + j*result.nrow()))
        Rcpp::stop("Worker differs from the serial result");
    }
  }
  return Rcpp::List::create(Rcpp::_["seconds"] = elapsed, Rcpp::_["values"] = result,
                            Rcpp::_["aligned"] = aligned, Rcpp::_["new"] = news);
  END_RCPP
}
