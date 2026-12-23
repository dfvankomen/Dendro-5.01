// The factory refuses a compact scheme whose P is singular on a one-element
// block with one wall, and builds the rest. Oracle: a second-derivative scheme
// is accepted exactly when it differentiates 1, x, x^2 and x^3 on that block.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "derivatives/derivs_factory.h"

using namespace dendroderivs;

static int checked = 0, failed = 0;

static void expect(bool ok, const std::string &what) {
    checked++;
    if (ok) return;
    failed++;
    std::printf("FAIL: %s\n", what.c_str());
}

static std::unique_ptr<Derivs> make(const std::string &name, unsigned int k,
                                    unsigned int eo) {
    const std::vector<double> zeros(16, 0.0);
    return k == 1 ? DerivsFactory::create_first_order(name, eo, zeros, 1,
                                                      "none", {})
                  : DerivsFactory::create_second_order(name, eo, zeros, 1,
                                                       "none", {});
}

// empty if the scheme builds, else the message
static std::string refusal(const std::string &name, unsigned int k,
                           unsigned int eo) {
    try {
        make(name, k, eo);
        return "";
    } catch (const std::exception &e) {
        return e.what();
    }
}

// largest error of f'' over x^0..x^3 on the active points, unit spacing
static double cubic_error(Derivs &d, unsigned int eo, unsigned int bflag) {
    const unsigned int n = 2 * eo + 1, pw = eo / 2, sz[3] = {n, n, n};
    const size_t tot = (size_t)n * n * n;
    d.set_maximum_block_size(tot);
    std::vector<double> u(tot), ddu(tot);
    const double center = 0.5 * (n - 1);
    double err          = 0.0;
    for (int p = 0; p <= 3; p++) {
        for (size_t i = 0; i < tot; i++) u[i] = std::pow(i % n - center, p);
        d.do_grad_x(ddu.data(), u.data(), 1.0, sz, bflag);
        for (unsigned int i = pw; i < n - pw; i++) {
            const double x     = i - center;
            const double exact = p < 2 ? 0.0 : p == 2 ? 2.0 : 6.0 * x;
            const double e =
                std::fabs(ddu[i + n * (pw + (size_t)n * pw)] - exact);
            err = std::isfinite(e) ? std::max(err, e) : HUGE_VAL;
        }
    }
    return err;
}

int main() {
    for (const char *name :
         {"JTT6", "JTP6", "BYUP6", "BYUP6R2", "2A6_1", "2A6_7",
          "BYU_A6_2ND_R060_OP1", "BYU_A6_2ND_R085_OP3"}) {
        const std::string msg = refusal(name, 2, 4);
        expect(msg.find(std::string("'") + name + "'") != std::string::npos &&
                   msg.find("Use element order 6") != std::string::npos,
               std::string(name) + " second derivative at element order 4: '" +
                   msg + "'");
        expect(refusal(name, 2, 6).empty(),
               std::string(name) + " second derivative at element order 6");
    }
    for (const char *name : {"JTT4", "JTT6", "JTP6", "BYUP6", "C6_1"})
        expect(refusal(name, 1, 4).empty(),
               std::string(name) + " first derivative at element order 4");
    for (const char *name :
         {"JTT4", "2C6_1", "BYU_C6_2nd_r_060_Op1", "E6Matrix", "JTT6Banded"})
        expect(refusal(name, 2, 4).empty(),
               std::string(name) + " second derivative at element order 4");
    expect(refusal("BYUP8", 2, 6).empty(),
           "BYUP8 second derivative at element order 6 (exactly 10 points)");

    expect(refusal("BYUP8", 1, 4).find("'BYUP8'") != std::string::npos,
           "BYUP8 first derivative at element order 4 (9 points needed)");

    // absolute: rounded tables reach 2e-3 and a singular P gives at least 1
    const double tol = 0.1;
    int built        = 0;
    for (const auto &entry : get_second_order_registry()) {
        const std::string &name = entry.first;
        // FIXME: these tables do not differentiate constants at any size
        if (name.rfind("2B4", 0) == 0 || name.rfind("2B6", 0) == 0) continue;
        for (unsigned int eo : {4u, 6u, 8u}) {
            std::unique_ptr<Derivs> d;
            try {
                // the registry entry itself skips the check
                d = entry.second(eo, "none", {}, std::vector<double>(16, 0.0),
                                 1);
            } catch (const std::exception &) {
                continue;  // the wall rows do not fit
            }
            built++;
            const bool refused = !refusal(name, 2, eo).empty();
            for (unsigned int face : {OCT_DIR_LEFT, OCT_DIR_RIGHT}) {
                const double err = cubic_error(*d, eo, 1u << face);
                expect(refused == (err >= tol),
                       name + " at element order " + std::to_string(eo) +
                           ", wall " + std::to_string(face) + ": error " +
                           std::to_string(err) +
                           (refused ? ", refused" : ", accepted"));
            }
        }
    }
    expect(built > 200, "only " + std::to_string(built) + " schemes built");

    std::printf("testSchemeFitsEleOrder: %d checked, %d failed -> %s\n",
                checked, failed, failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
