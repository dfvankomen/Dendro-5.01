// The characteristic face conditions on one block with all faces physical,
// against an analytic field. outflow_rhs: f_t = -v . grad f. exact_incoming_rhs:
// the exact f*_t for exact gradients (roundoff), and f*_t - v . (grad_h - grad)
// for E6 gradients, converging with h. Catches a wrong sign, component or edge
// mean in the incoming term. Exit code 0 = pass.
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
}  // namespace

int main() {
    // distinct in every face and component, so a wrong edge mean shows
    double vel[6][3];
    for (int d = 0; d < 6; d++)
        for (int a = 0; a < 3; a++) vel[d][a] = 0.3 + 0.17 * d - 0.45 * a;

    const unsigned int eo = 6, pw = 3, all = 63u;
    int fail = 0;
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
        size_t faces_seen = 0, touched = 0;
        dendro_bc::for_each_face_node_on(
            pmin, pmax, sz, all, pw,
            [&](unsigned int p, double, double, double, unsigned int faces) {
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
        if (prev > 0.0) fail += order < 3.5;  // 3.96 measured on this pair
        prev = e_fd;
    }
    printf("testBoundaryConditions: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
