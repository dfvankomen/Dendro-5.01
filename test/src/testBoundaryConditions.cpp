// The characteristic face conditions on one block with all faces physical,
// against an analytic field. outflow_rhs: f_t = -v . grad f. exact_incoming_rhs:
// the exact f*_t for exact gradients (roundoff), and f*_t - v . (grad_h - grad)
// for E6 gradients, converging with h. Catches a wrong sign, component or edge
// mean in the incoming term. sommerfeld_metric_rhs: sommerfeld_rhs for K = 1, and
// f_t of an outgoing ellipsoidal wave for a full K. Exit code 0 = pass.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "boundary_conditions.h"
#include "derivatives.h"

using namespace dendroderivs;

namespace {
const double K[3] = {0.7, -1.1, 0.5}, W = 1.3;
void exact(double x, double y, double z, double* g) {
    const double ph = K[0] * x + K[1] * y + K[2] * z + 0.4;
    g[0]            = W * std::sin(ph);  // f = cos(ph) at t = 0, f_t = W sin(ph)
    for (int a = 0; a < 3; a++) g[a + 1] = -K[a] * std::sin(ph);
}
const double UNSET = 123.0;

// K^-1 with every entry different, and u = sin(t - r) / r at t = 0
const double KINV[6] = {1.5, 0.3, -0.4, 1.1, 0.2, 2.1};
void outgoing(double x, double y, double z, double* u) {
    const double g[3] = {KINV[0] * x + KINV[1] * y + KINV[2] * z,
                         KINV[1] * x + KINV[3] * y + KINV[4] * z,
                         KINV[2] * x + KINV[4] * y + KINV[5] * z};
    const double r    = std::sqrt(x * g[0] + y * g[1] + z * g[2]);
    u[0]              = -std::sin(r) / r;
    for (int a = 0; a < 3; a++)
        u[a + 1] = (std::sin(r) / r - std::cos(r)) / r * g[a] / r;
    u[4] = std::cos(r) / r;
}

int sommerfeld_metric() {
    const unsigned int pw = 3, n = 19, sz[3] = {n, n, n};
    const double pmin[3] = {-1.7, -1.9, -2.1}, pmax[3] = {2.3, 2.6, 2.4};
    const size_t tot     = (size_t)n * n * n;
    std::vector<double> f(tot), dx(tot), dy(tot), dz(tot), ft(tot);
    for (unsigned int k = 0; k < n; k++)
        for (unsigned int j = 0; j < n; j++)
            for (unsigned int i = 0; i < n; i++) {
                const size_t p = i + n * (j + (size_t)n * k);
                double u[5];
                outgoing(pmin[0] + i * (pmax[0] - pmin[0]) / (n - 1),
                         pmin[1] + j * (pmax[1] - pmin[1]) / (n - 1),
                         pmin[2] + k * (pmax[2] - pmin[2]) / (n - 1), u);
                f[p]  = u[0];
                dx[p] = u[1];
                dy[p] = u[2];
                dz[p] = u[3];
                ft[p] = u[4];
            }
    const double one[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
    int fail            = 0;
    double iso_err      = 0.0;
    for (unsigned int bf : {0u, 1u, 2u, 4u, 8u, 16u, 32u, 63u}) {
        std::vector<double> iso(tot, UNSET), unit(tot, UNSET), met(tot, UNSET);
        dendro_bc::sommerfeld_rhs(iso.data(), f.data(), dx.data(), dy.data(),
                                  dz.data(), pmin, pmax, 1.7, 0.2, sz, bf, pw);
        dendro_bc::sommerfeld_metric_rhs(unit.data(), f.data(), dx.data(),
                                         dy.data(), dz.data(), pmin, pmax, 1.7,
                                         0.2, one, sz, bf, pw);
        dendro_bc::sommerfeld_metric_rhs(met.data(), f.data(), dx.data(),
                                         dy.data(), dz.data(), pmin, pmax, 1.0,
                                         0.0, KINV, sz, bf, pw);
        double e_unit = 0.0, e_wave = 0.0;
        size_t layers = 0;
        for (size_t p = 0; p < tot; p++) {
            e_unit = std::max(e_unit, std::fabs(unit[p] - iso[p]));
            if (met[p] != UNSET)
                e_wave = std::max(e_wave, std::fabs(met[p] - ft[p]));
            layers += (met[p] != UNSET) != (iso[p] != UNSET);
        }
        if (bf == 63u) {
            dendro_bc::sommerfeld_rhs(iso.data(), f.data(), dx.data(),
                                      dy.data(), dz.data(), pmin, pmax, 1.0,
                                      0.0, sz, bf, pw);
            for (size_t p = 0; p < tot; p++)
                if (iso[p] != UNSET)
                    iso_err = std::max(iso_err, std::fabs(iso[p] - ft[p]));
        }
        printf("sommerfeld bflag=%2u K=1 %.2e wave %.2e other nodes %zu\n", bf,
               e_unit, e_wave, layers);
        // roundoff bounds: a few ulp of O(1) terms
        fail += e_unit > 1e-13;
        fail += e_wave > 1e-13;
        fail += layers != 0;
    }
    printf("sommerfeld_rhs on the same wave: %.2e\n", iso_err);
    fail += iso_err < 1e-2;  // the wave does tell the two radii apart
    return fail;
}
}  // namespace

int main() {
    // distinct in every face and component, so a wrong edge mean shows
    double vel[6][3];
    for (int d = 0; d < 6; d++)
        for (int a = 0; a < 3; a++) vel[d][a] = 0.3 + 0.17 * d - 0.45 * a;

    const unsigned int eo = 6, pw = 3, all = 63u;
    int fail = sommerfeld_metric();
    double prev = 0.0;
    for (unsigned int ne : {2u, 4u}) {
        const unsigned int n = ne * eo + 1 + 2 * pw;
        const size_t tot     = (size_t)n * n * n;
        const unsigned int sz[3] = {n, n, n};
        const double h = 1.0 / (ne * eo);
        const double pmin[3] = {-0.2 - pw * h, 0.1 - pw * h, 0.3 - pw * h};
        const double pmax[3] = {pmin[0] + (n - 1) * h, pmin[1] + (n - 1) * h,
                                pmin[2] + (n - 1) * h};

        std::vector<double> f(tot), dx(tot), dy(tot), dz(tot), ex(tot), ey(tot),
            ez(tot), ft(tot);
        for (unsigned int k = 0; k < n; k++)
            for (unsigned int j = 0; j < n; j++)
                for (unsigned int i = 0; i < n; i++) {
                    const size_t p = i + n * (j + (size_t)n * k);
                    const double x = pmin[0] + i * h, y = pmin[1] + j * h,
                                 z = pmin[2] + k * h;
                    double g[4];
                    exact(x, y, z, g);
                    f[p]  = std::cos(K[0] * x + K[1] * y + K[2] * z + 0.4);
                    ft[p] = g[0];
                    ex[p] = g[1];
                    ey[p] = g[2];
                    ez[p] = g[3];
                }
        DendroDerivatives d("E6", "E6", eo);
        d.set_maximum_block_size(tot);
        d.grad_x(dx.data(), f.data(), h, sz, all);
        d.grad_y(dy.data(), f.data(), h, sz, all);
        d.grad_z(dz.data(), f.data(), h, sz, all);

        std::vector<double> out(tot, UNSET), inc(tot, UNSET), fd(tot, UNSET);
        dendro_bc::outflow_rhs(out.data(), ex.data(), ey.data(), ez.data(),
                               pmin, pmax, sz, all, pw, vel);
        dendro_bc::exact_incoming_rhs(inc.data(), ex.data(), ey.data(),
                                      ez.data(), pmin, pmax, sz, all, pw, vel,
                                      exact);
        dendro_bc::exact_incoming_rhs(fd.data(), dx.data(), dy.data(),
                                      dz.data(), pmin, pmax, sz, all, pw, vel,
                                      exact);

        double e_out = 0.0, e_exact = 0.0, e_ident = 0.0, e_fd = 0.0;
        size_t faces_seen = 0, touched = 0, wrong_faces = 0;
        dendro_bc::for_each_face_node_on(
            pmin, pmax, sz, all, pw,
            [&](unsigned int p, double, double, double, unsigned int got) {
                // faces from the node index, not from the walker
                const unsigned int q3[3] = {p % n, p / n % n, p / (n * n)};
                unsigned int faces       = 0;
                for (int a = 0; a < 3; a++) {
                    if (q3[a] == pw) faces |= 1u << (2 * a);
                    if (q3[a] == n - pw - 1) faces |= 1u << (2 * a + 1);
                }
                wrong_faces += faces != got;
                double v[3] = {0.0, 0.0, 0.0};
                int m = 0;
                for (int q = 0; q < 6; q++)
                    if (faces & (1u << q)) {
                        for (int a = 0; a < 3; a++) v[a] += vel[q][a];
                        m++;
                    }
                for (int a = 0; a < 3; a++) v[a] /= m;
                const double adv = v[0] * ex[p] + v[1] * ey[p] + v[2] * ez[p];
                const double err = v[0] * (dx[p] - ex[p]) +
                                   v[1] * (dy[p] - ey[p]) +
                                   v[2] * (dz[p] - ez[p]);
                e_out   = std::max(e_out, std::fabs(out[p] + adv));
                e_exact = std::max(e_exact, std::fabs(inc[p] - ft[p]));
                e_ident = std::max(e_ident, std::fabs(fd[p] - (ft[p] - err)));
                e_fd    = std::max(e_fd, std::fabs(fd[p] - ft[p]));
                faces_seen++;
            });
        for (size_t p = 0; p < tot; p++) touched += inc[p] != UNSET;

        const double order = prev > 0.0 ? std::log2(prev / e_fd) : 0.0;
        printf("ne=%u outflow %.2e exact %.2e identity %.2e E6 %.2e order %.2f\n",
               ne, e_out, e_exact, e_ident, e_fd, order);
        // roundoff bounds: a few ulp of O(1) terms
        fail += e_out > 1e-13;
        fail += e_exact > 1e-13;
        fail += e_ident > 1e-13;
        fail += touched != faces_seen;
        const size_t m = n - 2 * pw;
        fail += touched != m * m * m - (m - 2) * (m - 2) * (m - 2);
        fail += wrong_faces != 0;
        if (prev > 0.0) fail += order < 3.5;  // 3.96 measured on this pair
        prev = e_fd;
    }
    printf("testBoundaryConditions: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
