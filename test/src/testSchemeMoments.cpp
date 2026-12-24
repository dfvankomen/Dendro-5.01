/**
 * @brief First derivatives that must be exact for low polynomials are.
 * Oracle: the derivative of 1 is 0, of x is 1, of x^2 is 2x, at every point of
 * one x line of a block, away from the domain walls. Catches a coefficient
 * missing from, or scaled in, one row of a compact scheme or of its in-matrix
 * filter.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "derivatives.h"
#include "derivatives/derivs_factory.h"

namespace {

struct Case {
    const char* scheme;
    const char* filter;
    std::vector<double> filterCoeffs;
    double limit;  // absolute
};

// largest error of d/dx over x^0, x^1, x^2, along one line of the block
double worstError(const Case& c) {
    const int order = 6, pad = 3;
    const unsigned int n = 2 * order + 1 + 2 * pad, sz[3] = {n, n, n};
    const double h = 2.0 / (n - 1 - 2 * pad);
    const auto x   = [&](unsigned int i) { return ((int)i - pad) * h - 1.0; };
    auto deriv     = dendroderivs::DerivsFactory::create_first_order(
        c.scheme, order, {}, 0, c.filter, c.filterCoeffs);
    double worst = 0.0;
    for (int p = 0; p <= 2; p++) {
        std::vector<double> u((size_t)n * n * n), du(u.size(), 0.0);
        for (size_t q = 0; q < u.size(); q++) u[q] = std::pow(x(q % n), p);
        deriv->do_grad_x(du.data(), u.data(), h, sz, 0);
        for (unsigned int i = pad; i < n - pad; i++) {
            const double want = p == 0 ? 0.0 : p * std::pow(x(i), p - 1);
            const double err  = std::fabs(du[i + n * (pad + n * pad)] - want);
            worst = std::isnan(err) ? HUGE_VAL : std::max(worst, err);
        }
    }
    return worst;
}

}  // namespace

int main() {
    dendroderivs::initialize_derivatives();
    // the KIMBYU coefficients are optimized, not exact, hence the 1e-4 limit
    const std::vector<Case> cases = {
        {"E6Matrix", "none", {}, 1e-11},
        {"E6Matrix", "BYUT4", {0.4}, 1e-11},
        {"E6Matrix", "BYUT4", {0.2}, 1e-11},
        {"E6Matrix", "BYUT6", {0.4}, 1e-11},
        {"KIMBYU_7", "none", {}, 1e-4},
        {"KIMBYU_8", "none", {}, 1e-4},
        {"KIMBYU_9", "none", {}, 1e-4},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const double err = worstError(c);
        const bool ok    = err < c.limit;
        failures += !ok;
        std::printf("%s %s, filter %s %g: error %.1e\n", ok ? "ok  " : "FAIL",
                    c.scheme, c.filter,
                    c.filterCoeffs.empty() ? 0.0 : c.filterCoeffs[0], err);
    }
    std::printf("%s testSchemeMoments: %d wrong\n",
                failures ? "FAILED" : "PASS", failures);
    return failures ? 1 : 0;
}
