#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "derivatives.h"
#include "derivatives/derivs_explicit.h"  // deriv644_x<> for the direct-call arm
#include "derivatives/derivs_factory.h"

using namespace dendroderivs;

// compiler barrier: force a value to be treated as opaque (defeats
// devirtualization / constant-folding of the pointer). standard microbench
// trick; no-op on compilers without GNU inline asm.
#if defined(__GNUC__) || defined(__clang__)
template <typename T>
static inline void launder(T &v) {
    asm volatile("" : "+r"(v));
}
static inline void touch(void *p) { asm volatile("" : : "g"(p) : "memory"); }
#else
template <typename T>
static inline void launder(T &) {}
static inline void touch(void *) {}
#endif

// simple sine test function: u = sin(2*pi*x) * sin(2*pi*y) * sin(2*pi*z)
// analytical dx = 2*pi * cos(2*pi*x) * sin(2*pi*y) * sin(2*pi*z)
// analytical dxx = -4*pi^2 * sin(2*pi*x) * sin(2*pi*y) * sin(2*pi*z)
static void init_sine(double *u, double *du_true, double *duu_true,
                      const unsigned int *sz, double dx, double dy, double dz,
                      unsigned int pw) {
    const double twopi = 2.0 * M_PI;
    const unsigned int nx = sz[0], ny = sz[1], nz = sz[2];

    for (unsigned int k = 0; k < nz; k++) {
        double z = (k - (double)pw) * dz;
        for (unsigned int j = 0; j < ny; j++) {
            double y = (j - (double)pw) * dy;
            for (unsigned int i = 0; i < nx; i++) {
                double x = (i - (double)pw) * dx;
                unsigned int idx = i + j * nx + k * nx * ny;

                double sx = sin(twopi * x), cx = cos(twopi * x);
                double sy = sin(twopi * y);
                double sz_v = sin(twopi * z);

                u[idx] = sx * sy * sz_v;
                if (du_true)
                    du_true[idx] = twopi * cx * sy * sz_v;
                if (duu_true)
                    duu_true[idx] = -twopi * twopi * sx * sy * sz_v;
            }
        }
    }
}

static double compute_rmse(const double *a, const double *b, unsigned int n,
                           unsigned int pw, const unsigned int *sz) {
    // only compare interior points (skip padding)
    double sum = 0.0;
    unsigned int count = 0;
    const unsigned int nx = sz[0], ny = sz[1], nz = sz[2];

    for (unsigned int k = pw; k < nz - pw; k++) {
        for (unsigned int j = pw; j < ny - pw; j++) {
            for (unsigned int i = pw; i < nx - pw; i++) {
                unsigned int idx = i + j * nx + k * nx * ny;
                double diff = a[idx] - b[idx];
                sum += diff * diff;
                count++;
            }
        }
    }
    return count > 0 ? sqrt(sum / count) : 0.0;
}

/**
 * @brief Clone-safety check for the block-parallel model: each block-thread
 *        runs on its own clone(), so a clone must reproduce the original's
 *        output exactly.
 *
 * For each engine: build it, clone it, run grad_x on both, compare. Each engine
 * runs in a forked child so a clone that dereferences uninitialized state
 * (e.g. a null factorization) is reported as CRASH instead of taking down the
 * whole harness. Informational — does not gate the suite return code.
 */
static void run_clone_safety_check(unsigned int eleorder) {
    const unsigned int n     = eleorder * 2 + 1;
    const unsigned int sz[3] = {n, n, n};
    const unsigned int total = n * n * n;
    const double dx          = 0.05;
    const std::vector<std::string> names = {"E6", "E6Matrix", "JTT6",
                                            "JTT6Banded"};

    std::cout << "\n===== Clone-safety check (orig vs clone, grad_x) ====="
              << std::endl;
    std::cout << "each engine cloned then run; clone output must match original"
              << std::endl;
    std::cout << std::left << std::setw(16) << "engine" << "result"
              << std::endl;

    std::vector<double> empty, test_coeffs = {0.5};
    std::string no_filter = "none";
    auto &reg             = get_first_order_registry();

    for (auto &name : names) {
        std::cout.flush();
        pid_t pid = fork();
        if (pid == 0) {
            // child: build, clone, compare — any crash is contained here
            auto orig = reg.at(name)(eleorder, no_filter, empty, test_coeffs, 1);
            orig->set_maximum_block_size(total);
            auto cl = orig->clone();
            cl->set_maximum_block_size(total);

            std::vector<double> u(total), ref(total, 0.0), got(total, 0.0);
            for (unsigned int i = 0; i < total; i++) u[i] = sin(0.1 * i);
            orig->do_grad_x(ref.data(), u.data(), dx, sz, 0);
            cl->do_grad_x(got.data(), u.data(), dx, sz, 0);

            int rc = 0;
            for (unsigned int i = 0; i < total; i++)
                if (ref[i] != got[i]) {
                    rc = 2;
                    break;
                }
            _exit(rc);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        std::string res;
        if (WIFSIGNALED(status))
            res = "CRASH (signal " + std::to_string(WTERMSIG(status)) + ")";
        else if (WIFEXITED(status)) {
            int e = WEXITSTATUS(status);
            res   = (e == 0)   ? "OK (clone matches original)"
                    : (e == 2) ? "MISMATCH (clone != original)"
                               : "ERROR (exit " + std::to_string(e) + ")";
        } else
            res = "UNKNOWN";
        std::cout << std::left << std::setw(16) << name << res << std::endl;
    }
    std::cout << std::string(60, '-') << std::endl;
}

/**
 * @brief Settle the explicit-dispatch cost question with data: time the SAME
 *        E6 grad_x stencil reached three ways and report ns/call.
 *
 *   vtable  - virtual call through a laundered Derivs* base pointer
 *   rawptr  - indirect call through the cached raw fn pointer (current path)
 *   direct  - direct call to deriv644_x<3> that the compiler can inline
 *
 * All three run the identical stencil, so the deltas isolate dispatch +
 * lost-inlining cost. A small block maximizes the per-call dispatch fraction;
 * a large block shows how quickly it washes out against the O(n^3) loop.
 */
static void run_dispatch_microbench(unsigned int eleorder) {
    std::vector<double> empty_coeffs, test_coeffs = {0.5};
    std::string no_filter = "none";
    auto &first_reg       = get_first_order_registry();
    auto deriv = first_reg.at("E6")(eleorder, no_filter, empty_coeffs,
                                    test_coeffs, 1);
    Derivs *praw          = deriv.get();
    const unsigned int big = (4 * eleorder + 1) * (4 * eleorder + 1) *
                             (4 * eleorder + 1);
    deriv->set_maximum_block_size(big);

    const double dx                      = 0.05;
    const unsigned int iters             = 20000;
    const std::vector<unsigned int> ns_v = {2 * eleorder + 1, 4 * eleorder + 1};

    std::cout << "\n===== Dispatch microbench (E6 grad_x, ns/call) ====="
              << std::endl;
    std::cout << "same stencil, three dispatch paths; lower = faster"
              << std::endl;
    std::cout << std::left << std::setw(8) << "n" << std::setw(12) << "vtable"
              << std::setw(12) << "rawptr" << std::setw(12) << "direct"
              << "ptr-vs-direct" << std::endl;

    for (auto n : ns_v) {
        const unsigned int sz[3] = {n, n, n};
        const unsigned int total = n * n * n;
        std::vector<double> u(total), du(total, 0.0);
        for (unsigned int i = 0; i < total; i++) u[i] = sin(0.1 * i);

        auto best = [&](auto fn) {
            double b = 1e300;
            for (int rep = 0; rep < 5; rep++) {
                auto t0 = std::chrono::high_resolution_clock::now();
                for (unsigned int it = 0; it < iters; it++) {
                    fn();
                    touch(du.data());
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double nsc =
                    std::chrono::duration<double, std::nano>(t1 - t0).count() /
                    iters;
                if (nsc < b) b = nsc;
            }
            return b;
        };

        double tv = best([&]() {
            Derivs *p = praw;
            launder(p);  // opaque base ptr -> real vtable dispatch
            p->do_grad_x(du.data(), u.data(), dx, sz, 0);
        });
        double tr = best([&]() {
            Derivs::RawStencilFn f = praw->get_raw_grad_x();
            launder(f);  // opaque fn ptr -> real indirect call
            f(du.data(), u.data(), dx, sz, 0);
        });
        double td = best([&]() {
            deriv644_x<3>(du.data(), u.data(), dx, sz, 0);
        });

        std::cout << std::left << std::setw(8) << n << std::fixed
                  << std::setprecision(1) << std::setw(12) << tv
                  << std::setw(12) << tr << std::setw(12) << td
                  << std::setprecision(2) << (tr - td) << " ns" << std::endl;
    }
}

/**
 * @brief Verify the facade mixed 2nd-derivative API (grad_xy/xz/yz) against
 *        the analytical mixed second of the sine field, for each engine kind.
 *
 * Called twice: isotropic spacing, then anisotropic. The anisotropic case is
 * the real test of the per-axis fused scaling — matrix engines take the fused
 * single-pass kernel; the others compose two 1st-order passes. Runs on the
 * single (2*eleorder+1)^3 block the banded engine supports.
 *
 * @return number of failing (engine, direction) checks.
 */
static int run_mixed_second_test(unsigned int eleorder, double dx, double dy,
                                 double dz, const char *tag) {
    const unsigned int pw    = eleorder / 2;
    const unsigned int n     = eleorder * 2 + 1;
    const unsigned int sz[3] = {n, n, n};
    const unsigned int total = n * n * n;
    const double twopi       = 2.0 * M_PI;

    // u = sin(2pi x) sin(2pi y) sin(2pi z); analytical mixed seconds:
    //   d2/dxdy = (2pi)^2 cos(2pi x) cos(2pi y) sin(2pi z), etc.
    std::vector<double> u(total), txy(total), txz(total), tyz(total);
    for (unsigned int k = 0; k < n; k++) {
        double z = (k - (double)pw) * dz, sz_ = sin(twopi * z),
               cz = cos(twopi * z);
        for (unsigned int j = 0; j < n; j++) {
            double y = (j - (double)pw) * dy, sy = sin(twopi * y),
                   cy = cos(twopi * y);
            for (unsigned int i = 0; i < n; i++) {
                double x = (i - (double)pw) * dx, sx = sin(twopi * x),
                       cx = cos(twopi * x);
                unsigned int idx = i + j * n + k * n * n;
                u[idx]   = sx * sy * sz_;
                txy[idx] = twopi * twopi * cx * cy * sz_;
                txz[idx] = twopi * twopi * cx * sy * cz;
                tyz[idx] = twopi * twopi * sx * cy * cz;
            }
        }
    }

    struct EngineSpec {
        const char *name;
        const char *kind;
    };
    const std::vector<EngineSpec> engines = {
        {"E6", "explicit"},
        {"E6Matrix", "matrixonly"},
        {"JTT6", "compact"},
        {"JTT6Banded", "banded"},
    };

    std::cout << "\n===== Mixed 2nd-derivative API (" << tag << ", grad_xy/xz/yz, "
              << n << "^3) =====" << std::endl;
    std::cout << std::left << std::setw(20) << "engine" << std::setw(13)
              << "rmse_xy" << std::setw(13) << "rmse_xz" << std::setw(13)
              << "rmse_yz" << "status" << std::endl;

    int fails = 0;
    for (auto &eng : engines) {
        DendroDerivatives deriv(eng.name, eng.name, eleorder);
        deriv.set_maximum_block_size(total);

        std::vector<double> ws(total), dxy(total, 0.0), dxz(total, 0.0),
            dyz(total, 0.0);
        deriv.grad_xy(dxy.data(), u.data(), ws.data(), dx, dy, sz, 0);
        deriv.grad_xz(dxz.data(), u.data(), ws.data(), dx, dz, sz, 0);
        deriv.grad_yz(dyz.data(), u.data(), ws.data(), dy, dz, sz, 0);

        double exy = compute_rmse(dxy.data(), txy.data(), total, pw, sz);
        double exz = compute_rmse(dxz.data(), txz.data(), total, pw, sz);
        double eyz = compute_rmse(dyz.data(), tyz.data(), total, pw, sz);
        bool ok = std::isfinite(exy) && std::isfinite(exz) &&
                  std::isfinite(eyz) && exy < 10.0 && exz < 10.0 && eyz < 10.0;
        if (!ok) fails++;

        std::cout << std::left << std::setw(20) << eng.name << std::scientific
                  << std::setprecision(2) << std::setw(13) << exy
                  << std::setw(13) << exz << std::setw(13) << eyz
                  << (ok ? "OK" : "FAIL") << std::endl;
    }

    std::cout << std::string(60, '-') << std::endl;
    std::cout << "Mixed 2nd-derivative (" << tag << "): "
              << (fails == 0 ? "ALL OK" : std::to_string(fails) + " FAILED")
              << std::endl;
    return fails;
}

/**
 * @brief Time batch vs per-call derivatives for each engine kind and verify
 *        the batch output is bit-identical to the per-call output.
 *
 * Runs explicit / matrixonly / compact / banded at the given element order on a
 * single (2*eleorder+1)^3 block (banded only supports that single-block size).
 * Reports speedup = per-call_us / batch_us (>1 means batch wins) for grad_x/y/z
 * and grad_xx/yy/zz, plus an exact-match flag. The generator side uses these
 * numbers to decide whether to emit grad_*_batch instead of the per-call loop.
 *
 * @return number of (engine, nvars) rows whose batch output was NOT
 *         bit-identical to the per-call output (0 = all exact).
 */
static int run_batch_vs_percall(unsigned int eleorder) {
    const unsigned int pw    = eleorder / 2;
    const double dx = 0.05, dy = 0.05, dz = 0.05;
    const unsigned int iters = 200;

    // banded only supports the single-block size (2*eleorder+1); the other
    // engines run on a larger block so the per-call cost is well above timer
    // noise. n_small = 13, n_big = 25 at eleorder 6.
    const unsigned int n_small = eleorder * 2 + 1;
    const unsigned int n_big   = eleorder * 4 + 1;

    struct EngineSpec {
        const char *name;
        const char *kind;
        unsigned int n;
    };
    const std::vector<EngineSpec> engines = {
        {"E6", "explicit", n_big},
        {"E6Matrix", "matrixonly", n_big},
        {"JTT6", "compact", n_big},
        {"JTT6Banded", "banded", n_small},
    };
    const std::vector<unsigned int> var_counts = {1, 25};

    std::cout << "\n===== Batch vs per-call (ele_order " << eleorder
              << ") =====" << std::endl;
    std::cout << "speedup = per-call us / batch us  (>1 => batch faster)"
              << std::endl;
    std::cout << "gate: batch must be bit-identical and never slower than "
                 "per-call (>=~1.0)"
              << std::endl;

    int fails = 0;
    for (auto &eng : engines) {
        const unsigned int n     = eng.n;
        const unsigned int sz[3] = {n, n, n};
        const unsigned int total = n * n * n;

        DendroDerivatives deriv(eng.name, eng.name, eleorder);
        deriv.set_maximum_block_size(total);

        std::cout << "\n--- " << eng.name << " (" << eng.kind << ", " << n
                  << "^3) ---\n"
                  << std::left << std::setw(6) << "nvars" << std::setw(9)
                  << "x_spd" << std::setw(9) << "y_spd" << std::setw(9)
                  << "z_spd" << std::setw(9) << "xx_spd" << std::setw(9)
                  << "yy_spd" << std::setw(9) << "zz_spd" << "exact"
                  << std::endl;

        for (auto nv : var_counts) {
            std::vector<std::vector<double>> u(nv, std::vector<double>(total));
            std::vector<std::vector<double>> a(nv,
                                               std::vector<double>(total, 0.0));
            std::vector<std::vector<double>> b(nv,
                                               std::vector<double>(total, 0.0));
            for (unsigned int v = 0; v < nv; v++) {
                double phase = 0.3 * v;
                for (unsigned int idx = 0; idx < total; idx++) {
                    unsigned int i = idx % n, j = (idx / n) % n,
                                 k = idx / (n * n);
                    double x = (i - (double)pw) * dx + phase;
                    double y = (j - (double)pw) * dy;
                    double z = (k - (double)pw) * dz;
                    u[v][idx] = sin(2.0 * M_PI * x) * sin(2.0 * M_PI * y) *
                                sin(2.0 * M_PI * z);
                }
            }
            std::vector<const double *> up(nv);
            std::vector<double *> ap(nv), bp(nv);
            for (unsigned int v = 0; v < nv; v++) {
                up[v] = u[v].data();
                ap[v] = a[v].data();
                bp[v] = b[v].data();
            }

            // min of a few timed runs -> least noise from the tiny per-block
            // work; returns us per single call
            auto time_us = [&](auto fn) {
                double best = 1e300;
                for (int rep = 0; rep < 3; rep++) {
                    auto t0 = std::chrono::high_resolution_clock::now();
                    for (unsigned int it = 0; it < iters; it++) fn();
                    auto t1 = std::chrono::high_resolution_clock::now();
                    double us =
                        std::chrono::duration<double, std::micro>(t1 - t0)
                            .count() /
                        iters;
                    if (us < best) best = us;
                }
                return best;
            };

            bool exact = true;
            // run per-call into a[] and batch into b[], check identical, then
            // time both. percall_one(v,out) does one variable; batch_all(out)
            // does the whole batch.
            auto bench_dir = [&](auto percall_one, auto batch_all) {
                for (unsigned int v = 0; v < nv; v++) percall_one(v, ap[v]);
                batch_all(bp.data());
                for (unsigned int v = 0; v < nv && exact; v++)
                    for (unsigned int idx = 0; idx < total; idx++)
                        if (a[v][idx] != b[v][idx]) {
                            exact = false;
                            break;
                        }
                double pc = time_us([&]() {
                    for (unsigned int v = 0; v < nv; v++) percall_one(v, ap[v]);
                });
                double bt = time_us([&]() { batch_all(bp.data()); });
                return bt > 0.0 ? pc / bt : 0.0;
            };

            double xs = bench_dir(
                [&](unsigned int v, double *o) {
                    deriv.grad_x(o, u[v].data(), dx, sz, 0);
                },
                [&](double **o) {
                    deriv.grad_x_batch(o, up.data(), nv, dx, sz, 0);
                });
            double ys = bench_dir(
                [&](unsigned int v, double *o) {
                    deriv.grad_y(o, u[v].data(), dy, sz, 0);
                },
                [&](double **o) {
                    deriv.grad_y_batch(o, up.data(), nv, dy, sz, 0);
                });
            double zs = bench_dir(
                [&](unsigned int v, double *o) {
                    deriv.grad_z(o, u[v].data(), dz, sz, 0);
                },
                [&](double **o) {
                    deriv.grad_z_batch(o, up.data(), nv, dz, sz, 0);
                });
            double xxs = bench_dir(
                [&](unsigned int v, double *o) {
                    deriv.grad_xx(o, u[v].data(), dx, sz, 0);
                },
                [&](double **o) {
                    deriv.grad_xx_batch(o, up.data(), nv, dx, sz, 0);
                });
            double yys = bench_dir(
                [&](unsigned int v, double *o) {
                    deriv.grad_yy(o, u[v].data(), dy, sz, 0);
                },
                [&](double **o) {
                    deriv.grad_yy_batch(o, up.data(), nv, dy, sz, 0);
                });
            double zzs = bench_dir(
                [&](unsigned int v, double *o) {
                    deriv.grad_zz(o, u[v].data(), dz, sz, 0);
                },
                [&](double **o) {
                    deriv.grad_zz_batch(o, up.data(), nv, dz, sz, 0);
                });

            if (!exact) fails++;
            std::cout << std::left << std::setw(6) << nv << std::fixed
                      << std::setprecision(2) << std::setw(9) << xs
                      << std::setw(9) << ys << std::setw(9) << zs
                      << std::setw(9) << xxs << std::setw(9) << yys
                      << std::setw(9) << zzs << (exact ? "OK" : "FAIL")
                      << std::endl;
        }
    }

    std::cout << std::string(60, '-') << std::endl;
    std::cout << "Batch vs per-call exact-match: "
              << (fails == 0 ? "ALL OK" : std::to_string(fails) + " FAILED")
              << std::endl;
    return fails;
}

int main() {
    const unsigned int eleorder = 6;

    // run first, while the process is still single-threaded: this forks per
    // engine, and forking after libxsmm/OpenMP have spawned threads would
    // deadlock the child on an inherited lock.
    run_clone_safety_check(eleorder);

    const unsigned int pw = eleorder / 2;
    const unsigned int n = eleorder * 2 + 1;  // single block size
    const unsigned int sz[3] = {n, n, n};
    const unsigned int total = n * n * n;
    const double dx = 0.05, dy = 0.05, dz = 0.05;

    std::vector<double> u(total), du_true(total), duu_true(total);
    std::vector<double> du_computed(total, 0.0);

    init_sine(u.data(), du_true.data(), duu_true.data(), sz, dx, dy, dz, pw);

    // default args for factory
    // shipped operators: no coeffs (BYU headers add D_coeffs[0] to alpha0)
    std::vector<double> empty_coeffs;
    std::string no_filter = "none";
    unsigned int matID = 1;

    auto &first_reg = get_first_order_registry();
    auto &second_reg = get_second_order_registry();

    int pass = 0, fail = 0, total_tested = 0;

    std::cout << std::left << std::setw(20) << "Scheme"
              << std::setw(8) << "Order"
              << std::setw(15) << "RMSE (x)"
              << std::setw(10) << "Status" << std::endl;
    std::cout << std::string(53, '-') << std::endl;

    // per-scheme fields: explicit 8th order needs padding 4, so it runs at
    // element order 8; everything else at the default
    struct Field {
        unsigned int eo, pw, total, sz[3];
        std::vector<double> u, du, duu, out;
    };
    auto make_field = [&](unsigned int eo) {
        Field f;
        f.eo = eo;
        f.pw = eo / 2;
        f.sz[0] = f.sz[1] = f.sz[2] = 2 * eo + 1;
        f.total = f.sz[0] * f.sz[1] * f.sz[2];
        f.u.resize(f.total);
        f.du.resize(f.total);
        f.duu.resize(f.total);
        f.out.assign(f.total, 0.0);
        init_sine(f.u.data(), f.du.data(), f.duu.data(), f.sz, dx, dy, dz, f.pw);
        return f;
    };
    Field f_default = make_field(eleorder), f_eo8 = make_field(8);
    auto field_for = [&](const std::string &s) -> Field & {
        return (s == "E8" || s == "E8Simd") ? f_eo8 : f_default;
    };
    // schemes that cannot be constructed as registered, with the reason
    auto skip_reason = [](const std::string &s) -> const char * {
        if (s == "BorisO6Eta")
            return "Dirichlet closure has 2 rows but the eta interior Q is 7 "
                   "points wide (half-width 3): a third closure row is not "
                   "derived";
        return nullptr;
    };
    int skipped = 0;

    // test all first-order schemes
    for (auto &[name, creator] : first_reg) {
        if (name == "KIMBYU_17") continue;  // throws by design
        total_tested++;
        Field &F = field_for(name);
        if (const char *why = skip_reason(name)) {
            std::cout << std::setw(20) << name << std::setw(8) << "1st"
                      << std::setw(15) << "N/A" << "SKIP: " << why << std::endl;
            skipped++;
            continue;
        }
        std::fill(F.out.begin(), F.out.end(), 0.0);

        try {
            auto deriv = creator(F.eo, no_filter, empty_coeffs,
                                 empty_coeffs, matID);
            if (!deriv) {
                std::cout << std::setw(20) << name << std::setw(8) << "1st"
                          << std::setw(15) << "N/A"
                          << "FAIL (null)" << std::endl;
                fail++;
                continue;
            }

            // ===================================================
            // NOTE: set_maximum_block_size MUST be called on every
            // Derivs instance (and on each clone for OMP) before
            // do_grad_y/z. Matrix-based subclasses size a 2*Nx*Ny*Nz
            // workspace from this. Skipping it now lazy-grows on
            // demand, but you'll pay heap reallocations in the hot
            // loop — always size up front in real solvers.
            // ===================================================
            deriv->set_maximum_block_size(F.total);
            deriv->do_grad_x(F.out.data(), F.u.data(), dx, F.sz, 0);

            double rmse = compute_rmse(F.out.data(), F.du.data(),
                                       F.total, F.pw, F.sz);

            // check for NaN or unreasonable values
            bool has_nan = std::isnan(rmse) || std::isinf(rmse);
            bool reasonable = rmse < 10.0;  // very loose check

            if (!has_nan && reasonable) {
                std::cout << std::setw(20) << name << std::setw(8) << "1st"
                          << std::setw(15) << std::scientific
                          << std::setprecision(3) << rmse
                          << "OK" << std::endl;
                pass++;
            } else {
                std::cout << std::setw(20) << name << std::setw(8) << "1st"
                          << std::setw(15) << rmse
                          << "FAIL" << std::endl;
                fail++;
            }
        } catch (const std::exception &e) {
            std::cout << std::setw(20) << name << std::setw(8) << "1st"
                      << std::setw(15) << "N/A"
                      << "EXCEPT: " << e.what() << std::endl;
            fail++;
        }
    }

    // test all second-order schemes
    for (auto &[name, creator] : second_reg) {
        total_tested++;
        Field &F = field_for(name);
        if (const char *why = skip_reason(name)) {
            std::cout << std::setw(20) << name << std::setw(8) << "2nd"
                      << std::setw(15) << "N/A" << "SKIP: " << why << std::endl;
            skipped++;
            continue;
        }
        std::fill(F.out.begin(), F.out.end(), 0.0);

        try {
            auto deriv = creator(F.eo, no_filter, empty_coeffs,
                                 empty_coeffs, matID);
            if (!deriv) {
                std::cout << std::setw(20) << name << std::setw(8) << "2nd"
                          << std::setw(15) << "N/A"
                          << "FAIL (null)" << std::endl;
                fail++;
                continue;
            }

            deriv->set_maximum_block_size(F.total);
            deriv->do_grad_x(F.out.data(), F.u.data(), dx, F.sz, 0);

            double rmse = compute_rmse(F.out.data(), F.duu.data(),
                                       F.total, F.pw, F.sz);

            bool has_nan = std::isnan(rmse) || std::isinf(rmse);
            bool reasonable = rmse < 100.0;  // 2nd order can be larger

            if (!has_nan && reasonable) {
                std::cout << std::setw(20) << name << std::setw(8) << "2nd"
                          << std::setw(15) << std::scientific
                          << std::setprecision(3) << rmse
                          << "OK" << std::endl;
                pass++;
            } else {
                std::cout << std::setw(20) << name << std::setw(8) << "2nd"
                          << std::setw(15) << rmse
                          << "FAIL" << std::endl;
                fail++;
            }
        } catch (const std::exception &e) {
            std::cout << std::setw(20) << name << std::setw(8) << "2nd"
                      << std::setw(15) << "N/A"
                      << "EXCEPT: " << e.what() << std::endl;
            fail++;
        }
    }

    std::cout << std::string(53, '-') << std::endl;
    std::cout << "Total: " << total_tested << "  Pass: " << pass
              << "  Fail: " << fail << "  Skip: " << skipped << std::endl;

    // ---- coefficient sensitivity test ----
    // verify that BYU/coeff-accepting schemes actually change output when
    // coefficients change. if the matrices are truly parameterized, different
    // coeffs should give different RMSE.
    std::cout << "\n===== Coefficient sensitivity test =====" << std::endl;
    std::cout << std::left << std::setw(16) << "Scheme"
              << std::setw(14) << "RMSE(c1)"
              << std::setw(14) << "RMSE(c2)"
              << std::setw(14) << "RMSE(c3)"
              << "Changed?" << std::endl;
    std::cout << std::string(60, '-') << std::endl;

    // schemes that accept coefficients (pattern C)
    std::vector<std::string> coeff_schemes = {
        "BYUT4", "BYUT6", "BYUT6R2", "BYUT6R3", "BYUP6", "BYUP6R2",
        "BYUT4R1", "BYUT4R2", "BYUT64R3", "BYUP8",
    };

    std::vector<std::vector<double>> coeff_sets = {
        {0.1, 0.1, 0.1, 0.1, 0.1},
        {0.3, 0.2, 0.1, 0.05, 0.01},
        {0.5, 0.4, 0.3, 0.2, 0.1},
    };

    int coeff_pass = 0, coeff_fail = 0;

    for (auto &scheme_name : coeff_schemes) {
        auto it = first_reg.find(scheme_name);
        if (it == first_reg.end()) continue;

        double rmses[3] = {};
        bool all_ok = true;

        for (int ci = 0; ci < 3; ci++) {
            std::fill(du_computed.begin(), du_computed.end(), 0.0);
            try {
                auto deriv = it->second(eleorder, no_filter, empty_coeffs,
                                        coeff_sets[ci], matID);
                if (!deriv) { all_ok = false; break; }
                deriv->set_maximum_block_size(total);
                deriv->do_grad_x(du_computed.data(), u.data(), dx, sz, 0);
                rmses[ci] = compute_rmse(du_computed.data(), du_true.data(),
                                         total, pw, sz);
            } catch (...) {
                all_ok = false;
                break;
            }
        }

        if (!all_ok) {
            std::cout << std::setw(16) << scheme_name << "CONSTRUCTION FAILED"
                      << std::endl;
            coeff_fail++;
            continue;
        }

        // check that at least two of the three are different
        bool changed = (std::abs(rmses[0] - rmses[1]) > 1e-15) ||
                       (std::abs(rmses[1] - rmses[2]) > 1e-15);

        std::cout << std::setw(16) << scheme_name
                  << std::setw(14) << std::scientific << std::setprecision(3)
                  << rmses[0]
                  << std::setw(14) << rmses[1]
                  << std::setw(14) << rmses[2]
                  << (changed ? "YES" : "NO (PROBLEM)") << std::endl;

        if (changed) coeff_pass++;
        else coeff_fail++;
    }

    std::cout << std::string(60, '-') << std::endl;
    std::cout << "Coeff test: " << coeff_pass << " pass, " << coeff_fail
              << " fail" << std::endl;

    // ---- batch API test ----
    // verify that grad_x_batch gives the same results as calling grad_x
    // individually for each variable. tests both explicit and compact paths.
    std::cout << "\n===== Batch API test =====" << std::endl;

    int batch_pass = 0, batch_fail = 0;

    std::vector<std::string> batch_test_types = {"E6", "JTT6"};

    for (auto &dtype : batch_test_types) {
        DendroDerivatives deriv_obj(dtype, dtype, eleorder);
        // NOTE: DendroDerivatives.set_maximum_block_size forwards to BOTH
        // the 1st- and 2nd-order Derivs it owns. This must be called once
        // per object (and once per copy/clone) — see the Derivs class
        // docstring "Workspace sizing" section for the full contract.
        deriv_obj.set_maximum_block_size(total);

        const unsigned int n_test_vars = 4;

        // build distinct inputs (different phase shifts)
        std::vector<std::vector<double>> inputs(n_test_vars, std::vector<double>(total));
        std::vector<std::vector<double>> du_single(n_test_vars, std::vector<double>(total, 0.0));
        std::vector<std::vector<double>> du_batch(n_test_vars, std::vector<double>(total, 0.0));

        for (unsigned int v = 0; v < n_test_vars; v++) {
            double phase = 0.3 * v;
            for (unsigned int k = 0; k < sz[2]; k++)
                for (unsigned int j = 0; j < sz[1]; j++)
                    for (unsigned int i = 0; i < sz[0]; i++) {
                        unsigned int idx = i + j * sz[0] + k * sz[0] * sz[1];
                        double x = (i - (double)pw) * dx;
                        double y = (j - (double)pw) * dy;
                        double z = (k - (double)pw) * dz;
                        inputs[v][idx] = sin(2.0 * M_PI * (x + phase)) *
                                         sin(2.0 * M_PI * y) *
                                         sin(2.0 * M_PI * z);
                    }
        }

        // individual calls
        for (unsigned int v = 0; v < n_test_vars; v++)
            deriv_obj.grad_x(du_single[v].data(), inputs[v].data(), dx, sz, 0);

        // batch call
        std::vector<double *> du_ptrs(n_test_vars);
        std::vector<const double *> u_ptrs(n_test_vars);
        for (unsigned int v = 0; v < n_test_vars; v++) {
            du_ptrs[v] = du_batch[v].data();
            u_ptrs[v]  = inputs[v].data();
        }
        deriv_obj.grad_x_batch(du_ptrs.data(), u_ptrs.data(), n_test_vars, dx, sz, 0);

        // compare
        bool all_match = true;
        for (unsigned int v = 0; v < n_test_vars; v++) {
            double max_diff = 0.0;
            for (unsigned int i = 0; i < total; i++) {
                double diff = std::abs(du_single[v][i] - du_batch[v][i]);
                max_diff = std::max(max_diff, diff);
            }
            if (max_diff > 1e-14) {
                std::cout << dtype << " var " << v << ": max_diff=" << max_diff
                          << " FAIL" << std::endl;
                all_match = false;
            }
        }

        if (all_match) {
            std::cout << dtype << " grad_x_batch: " << n_test_vars
                      << " vars match individual calls - OK" << std::endl;
            batch_pass++;
        } else {
            batch_fail++;
        }

        // also test y and z batch
        for (unsigned int v = 0; v < n_test_vars; v++) {
            std::fill(du_single[v].begin(), du_single[v].end(), 0.0);
            std::fill(du_batch[v].begin(), du_batch[v].end(), 0.0);
        }
        for (unsigned int v = 0; v < n_test_vars; v++)
            deriv_obj.grad_y(du_single[v].data(), inputs[v].data(), dy, sz, 0);
        deriv_obj.grad_y_batch(du_ptrs.data(), u_ptrs.data(), n_test_vars, dy, sz, 0);

        all_match = true;
        for (unsigned int v = 0; v < n_test_vars; v++) {
            for (unsigned int i = 0; i < total; i++) {
                double diff = std::abs(du_single[v][i] - du_batch[v][i]);
                if (diff > 1e-14) { all_match = false; break; }
            }
        }
        std::cout << dtype << " grad_y_batch: "
                  << (all_match ? "OK" : "FAIL") << std::endl;
        if (all_match) batch_pass++; else batch_fail++;

        for (unsigned int v = 0; v < n_test_vars; v++) {
            std::fill(du_single[v].begin(), du_single[v].end(), 0.0);
            std::fill(du_batch[v].begin(), du_batch[v].end(), 0.0);
        }
        for (unsigned int v = 0; v < n_test_vars; v++)
            deriv_obj.grad_z(du_single[v].data(), inputs[v].data(), dz, sz, 0);
        deriv_obj.grad_z_batch(du_ptrs.data(), u_ptrs.data(), n_test_vars, dz, sz, 0);

        all_match = true;
        for (unsigned int v = 0; v < n_test_vars; v++) {
            for (unsigned int i = 0; i < total; i++) {
                double diff = std::abs(du_single[v][i] - du_batch[v][i]);
                if (diff > 1e-14) { all_match = false; break; }
            }
        }
        std::cout << dtype << " grad_z_batch: "
                  << (all_match ? "OK" : "FAIL") << std::endl;
        if (all_match) batch_pass++; else batch_fail++;
    }

    std::cout << std::string(60, '-') << std::endl;
    std::cout << "Batch test: " << batch_pass << " pass, " << batch_fail
              << " fail" << std::endl;

    // ---- fused-block correctness + batch profiling sweep ----
    // fused blocks stack multiple element blocks into one cfd solve.
    // block size formula: eleorder * (ninterior + 1) + 1
    //   ninterior=1 -> 13 (the existing single-block case)
    //   ninterior=2 -> 19 (two blocks fused)
    //   ninterior=3 -> 25 (three blocks fused)
    // verifies correctness (RMSE of batch grad_x vs analytical) and
    // benchmarks individual vs batch at each fused size
    std::cout << "\n===== Fused-block sweep (correctness + batch profiling) ====="
              << std::endl;

    // E6 is explicit (stencil-based), E6Matrix and JTT6 are CFDs using the
    // matmul path — comparison shows CFD overhead vs explicit
    std::vector<std::string> profile_types = {"E6", "E6Matrix", "JTT6"};
    std::vector<unsigned int> fused_counts = {1, 2, 3};
    std::vector<unsigned int> var_counts = {1, 4, 8, 24};
    const unsigned int profile_iters = 5000;

    // prewarm libxsmm kernel caches for every shape we'll hit in this sweep.
    // exercises the thread-safe prewarm path and makes the first calls cheap
    std::vector<BlockShape> prewarm_shapes;
    for (auto ninterior : fused_counts) {
        unsigned int fn = eleorder * (ninterior + 1) + 1;
        prewarm_shapes.push_back({fn, fn, fn});
    }
    prewarm_kernel_cache(prewarm_shapes, pw);

    int fused_pass = 0, fused_fail = 0;

    for (auto &dtype : profile_types) {
        // size the derivs object for the largest block we'll see in this sweep
        unsigned int max_n = eleorder * (*std::max_element(fused_counts.begin(),
                                                           fused_counts.end()) + 1) + 1;
        unsigned int max_total = max_n * max_n * max_n;

        DendroDerivatives deriv_obj(dtype, dtype, eleorder);
        deriv_obj.set_maximum_block_size(max_total);

        std::cout << "\n--- " << dtype << " ---" << std::endl;
        std::cout << std::left << std::setw(6) << "n"
                  << std::setw(11) << "rmse_x"
                  << std::setw(6) << "nvars"
                  << std::setw(11) << "x_batch"
                  << std::setw(11) << "y_batch"
                  << std::setw(11) << "z_batch"
                  << std::setw(11) << "total(us)"
                  << std::endl;

        for (auto ninterior : fused_counts) {
            unsigned int fn = eleorder * (ninterior + 1) + 1;
            unsigned int fsz[3] = {fn, fn, fn};
            unsigned int ftotal = fn * fn * fn;

            // build a sine-derivative ground truth at this block size
            std::vector<double> u_true(ftotal), du_true_x(ftotal);
            init_sine(u_true.data(), du_true_x.data(), nullptr, fsz, dx, dy, dz, pw);

            // run batch grad_x on a single-variable batch and compare rmse
            // to analytical — easy check that the larger n "just works"
            std::vector<double> du_out(ftotal, 0.0);
            double *du_ptr_single          = du_out.data();
            const double *u_ptr_single     = u_true.data();
            deriv_obj.grad_x_batch(&du_ptr_single, &u_ptr_single, 1, dx, fsz, 0);
            double rmse_x = compute_rmse(du_out.data(), du_true_x.data(),
                                         ftotal, pw, fsz);
            bool ok = std::isfinite(rmse_x) && rmse_x < 10.0;
            if (ok) fused_pass++; else fused_fail++;

            for (auto nv : var_counts) {
                // allocate variable data at this block size
                std::vector<std::vector<double>> u_data(nv,
                    std::vector<double>(ftotal));
                std::vector<std::vector<double>> du_data(nv,
                    std::vector<double>(ftotal, 0.0));

                for (unsigned int v = 0; v < nv; v++) {
                    double phase = 0.3 * v;
                    for (unsigned int idx = 0; idx < ftotal; idx++) {
                        unsigned int i = idx % fsz[0];
                        unsigned int j = (idx / fsz[0]) % fsz[1];
                        double x = (i - (double)pw) * dx;
                        double y = (j - (double)pw) * dy;
                        u_data[v][idx] = sin(2.0 * M_PI * (x + phase) + y);
                    }
                }

                std::vector<double *> du_ptrs(nv);
                std::vector<const double *> u_ptrs(nv);
                for (unsigned int v = 0; v < nv; v++) {
                    du_ptrs[v] = du_data[v].data();
                    u_ptrs[v]  = u_data[v].data();
                }

                // warmup each direction
                deriv_obj.grad_x_batch(du_ptrs.data(), u_ptrs.data(), nv, dx,
                                       fsz, 0);
                deriv_obj.grad_y_batch(du_ptrs.data(), u_ptrs.data(), nv, dy,
                                       fsz, 0);
                deriv_obj.grad_z_batch(du_ptrs.data(), u_ptrs.data(), nv, dz,
                                       fsz, 0);

                auto time_us = [&](auto fn_call) {
                    auto t0 = std::chrono::high_resolution_clock::now();
                    for (unsigned int iter = 0; iter < profile_iters; iter++)
                        fn_call();
                    auto t1 = std::chrono::high_resolution_clock::now();
                    return std::chrono::duration<double, std::micro>(t1 - t0)
                               .count() /
                           profile_iters;
                };

                double xb = time_us([&]() {
                    deriv_obj.grad_x_batch(du_ptrs.data(), u_ptrs.data(), nv,
                                           dx, fsz, 0);
                });
                double yb = time_us([&]() {
                    deriv_obj.grad_y_batch(du_ptrs.data(), u_ptrs.data(), nv,
                                           dy, fsz, 0);
                });
                double zb = time_us([&]() {
                    deriv_obj.grad_z_batch(du_ptrs.data(), u_ptrs.data(), nv,
                                           dz, fsz, 0);
                });

                std::cout << std::setw(6) << fn
                          << std::scientific << std::setprecision(1)
                          << std::setw(11) << rmse_x
                          << std::fixed << std::setprecision(3)
                          << std::setw(6) << nv
                          << std::setw(11) << xb
                          << std::setw(11) << yb
                          << std::setw(11) << zb
                          << std::setw(11) << (xb + yb + zb)
                          << std::endl;
            }
        }
    }

    std::cout << std::string(60, '-') << std::endl;
    std::cout << "Fused-block correctness: " << fused_pass << " pass, "
              << fused_fail << " fail" << std::endl;

    // quantify explicit-dispatch overhead (vtable vs raw fn ptr vs direct)
    run_dispatch_microbench(eleorder);

    // mixed 2nd-derivative facade API: isotropic + anisotropic (the latter
    // exercises the per-axis fused scaling)
    int mixed_fail = run_mixed_second_test(eleorder, 0.05, 0.05, 0.05,
                                           "isotropic") +
                     run_mixed_second_test(eleorder, 0.02, 0.013, 0.01,
                                           "anisotropic");

    // batch-vs-per-call timing + bit-identical gate for all four engine kinds
    int bench_fail = run_batch_vs_percall(eleorder);

    return (fail > 0 || coeff_fail > 0 || batch_fail > 0 || fused_fail > 0 ||
            mixed_fail > 0 || bench_fail > 0)
               ? 1
               : 0;
}
