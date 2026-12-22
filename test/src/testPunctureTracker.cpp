// Oracle: under beta = -Omega x (x - c) a puncture rotates rigidly about c, and
// octree interpolation of a linear shift is exact to roundoff. Catches: a
// first-order update, tracker state kept outside the caller's velocity, a changed
// forward-Euler result. Misses: a shift read at the wrong time level (it does not
// depend on time) and a solver's checkpoint code.

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include "TreeNode.h"
#include "mesh.h"
#include "meshUtils.h"
#include "punctureTracker.h"

namespace {

constexpr unsigned int NBH     = 2;
constexpr double OMEGA[3]      = {0.3, -0.5, 1.0};
constexpr double CENTER[3]     = {0.1, -0.2, 0.05};
constexpr double START[NBH][3] = {{0.8, 0.1, -0.2}, {-0.6, -0.5, 0.3}};
constexpr double T_END         = 2.0;
constexpr unsigned int BETA[3] = {0, 1, 2};

struct Grid {
    ot::Mesh* mesh;
    double* vars[3];
    Point grid[2], dom[2];
};

struct State {
    Point x[NBH], vel[NBH];
    bool hasVel = false;
};

State initial_state() {
    State s;
    for (unsigned int b = 0; b < NBH; b++)
        s.x[b] = Point(START[b][0], START[b][1], START[b][2]);
    return s;
}

void track(const Grid& g, State& s, double dt, bool carry) {
    Point out[NBH];
    if (carry)
        dendro_gr::trackPunctures(g.mesh, const_cast<double**>(g.vars), BETA,
                                  s.x, out, NBH, g.grid, g.dom, dt, s.vel,
                                  &s.hasVel);
    else
        dendro_gr::trackPunctures(g.mesh, const_cast<double**>(g.vars), BETA,
                                  s.x, out, NBH, g.grid, g.dom, dt);
    for (unsigned int b = 0; b < NBH; b++) s.x[b] = out[b];
}

// Rodrigues rotation of the start point by |Omega| t
Point exact(unsigned int b, double t) {
    const double w = std::sqrt(OMEGA[0] * OMEGA[0] + OMEGA[1] * OMEGA[1] +
                               OMEGA[2] * OMEGA[2]);
    double n[3], r[3];
    for (int d = 0; d < 3; d++) {
        n[d] = OMEGA[d] / w;
        r[d] = START[b][d] - CENTER[d];
    }
    const double c = std::cos(w * t), s = std::sin(w * t);
    const double nr     = n[0] * r[0] + n[1] * r[1] + n[2] * r[2];
    const double nxr[3] = {n[1] * r[2] - n[2] * r[1], n[2] * r[0] - n[0] * r[2],
                           n[0] * r[1] - n[1] * r[0]};
    double x[3];
    for (int d = 0; d < 3; d++)
        x[d] = CENTER[d] + c * r[d] + s * nxr[d] + (1 - c) * nr * n[d];
    return Point(x[0], x[1], x[2]);
}

double orbit_error(const Grid& g, unsigned int nsteps, bool carry) {
    State s = initial_state();
    if (carry) track(g, s, 0.0, true);
    for (unsigned int i = 0; i < nsteps; i++)
        track(g, s, T_END / nsteps, carry);
    double err = 0.0;
    for (unsigned int b = 0; b < NBH; b++)
        err = std::max(err, (s.x[b] - exact(b, T_END)).abs());
    return err;
}

bool same_bits(const Point* a, const Point* b) {
    for (unsigned int i = 0; i < NBH; i++) {
        const double u[3] = {a[i].x(), a[i].y(), a[i].z()};
        const double v[3] = {b[i].x(), b[i].y(), b[i].z()};
        if (std::memcmp(u, v, sizeof(u)) != 0) return false;
    }
    return true;
}

// forward Euler written out here, independent of the tracker
void inline_euler(const Grid& g, Point* x, double dt) {
    double pts[3 * NBH], beta[3][NBH] = {}, local[3 * NBH] = {},
                         sum[3 * NBH] = {};
    for (unsigned int b = 0; b < NBH; b++) {
        pts[3 * b]     = x[b].x();
        pts[3 * b + 1] = x[b].y();
        pts[3 * b + 2] = x[b].z();
    }
    if (g.mesh->isActive()) {
        std::vector<unsigned int> valid;
        for (int d = 0; d < 3; d++)
            ot::da::interpolateToCoords(g.mesh, g.vars[d], pts, 3 * NBH, g.grid,
                                        g.dom, beta[d], valid);
        for (unsigned int b : valid)
            for (int d = 0; d < 3; d++) local[3 * b + d] = beta[d][b];
    }
    MPI_Allreduce(local, sum, 3 * NBH, MPI_DOUBLE, MPI_SUM,
                  g.mesh->getMPIGlobalCommunicator());
    for (unsigned int b = 0; b < NBH; b++)
        x[b] = Point(x[b].x() - sum[3 * b] * dt, x[b].y() - sum[3 * b + 1] * dt,
                     x[b].z() - sum[3 * b + 2] * dt);
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, npes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &npes);
    m_uiMaxDepth = 6;
    _InitializeHcurve(m_uiDim);

    const unsigned int eOrder = 4;
    const double lo = -2.0, hi = 2.0;
    std::function<double(double, double, double)> refine =
        [](double x, double y, double z) {
            const double s  = 1.0 / (1u << m_uiMaxDepth);
            const double dx = x * s - 0.6, dy = y * s - 0.5, dz = z * s - 0.5;
            return std::exp(-80.0 * (dx * dx + dy * dy + dz * dz));
        };
    std::vector<ot::TreeNode> tree;
    function2Octree(refine, tree, m_uiMaxDepth, 1e-3, eOrder, comm);

    Grid g;
    g.mesh = ot::createMesh(tree.data(), tree.size(), eOrder, comm, 1,
                            ot::SM_TYPE::FDM, DENDRO_DEFAULT_GRAIN_SZ, 0.1,
                            DENDRO_DEFAULT_SF_K);
    g.mesh->setDomainBounds(Point(lo, lo, lo), Point(hi, hi, hi));
    const double G = (double)(1u << m_uiMaxDepth);
    g.grid[0]      = Point(0, 0, 0);
    g.grid[1]      = Point(G, G, G);
    g.dom[0]       = Point(lo, lo, lo);
    g.dom[1]       = Point(hi, hi, hi);

    std::function<void(double, double, double, double*)> shift =
        [](double x, double y, double z, double* v) {
            const double r[3] = {x - CENTER[0], y - CENTER[1], z - CENTER[2]};
            v[0]              = -(OMEGA[1] * r[2] - OMEGA[2] * r[1]);
            v[1]              = -(OMEGA[2] * r[0] - OMEGA[0] * r[2]);
            v[2]              = -(OMEGA[0] * r[1] - OMEGA[1] * r[0]);
        };
    double* beta = g.mesh->createCGVector<double>(shift, 3);
    if (g.mesh->isActive()) {
        g.mesh->readFromGhostBegin(beta, 3);
        g.mesh->readFromGhostEnd(beta, 3);
    }
    for (int d = 0; d < 3; d++)
        g.vars[d] = beta ? beta + d * g.mesh->getDegOfFreedom() : nullptr;

    int failures = 0;
    auto check   = [&](bool ok, const char* what) {
        if (!rank) std::printf("  %s: %s\n", what, ok ? "ok" : "FAIL");
        if (!ok) failures++;
    };

    // seeding call: dt = 0
    {
        State s = initial_state();
        track(g, s, 0.0, true);
        check(same_bits(s.x, initial_state().x) && s.hasVel,
              "dt = 0 stores a velocity without moving");
    }

    // halving dt divides the error by 2^order; +-0.5 and +-0.3 allow for the
    // next order at the coarsest pair and still separate order 1 from order 2
    {
        bool heunOk = true, eulerOk = true;
        double prevH = 0.0, prevE = 0.0;
        for (unsigned int n = 20; n <= 160; n *= 2) {
            const double h = orbit_error(g, n, true);
            const double e = orbit_error(g, n, false);
            if (!rank)
                std::printf(
                    "    n %3u  heun %.3e (ratio %.3f)  euler %.3e "
                    "(ratio %.3f)\n",
                    n, h, prevH ? prevH / h : 0.0, e, prevE ? prevE / e : 0.0);
            if (prevH) {
                heunOk  = heunOk && prevH / h > 3.5 && prevH / h < 4.5;
                eulerOk = eulerOk && prevE / e > 1.7 && prevE / e < 2.3;
            }
            prevH = h;
            prevE = e;
        }
        check(heunOk, "with velocity: second order");
        check(eulerOk, "without velocity: first order");
    }

    // restart: the state copied out and back continues bit for bit
    {
        const unsigned int n = 40, split = 17;
        const double dt = T_END / n;
        State whole     = initial_state();
        track(g, whole, 0.0, true);
        State head = whole;
        for (unsigned int i = 0; i < n; i++) track(g, whole, dt, true);
        for (unsigned int i = 0; i < split; i++) track(g, head, dt, true);

        double saved[NBH][6];
        const bool savedHasVel = head.hasVel;
        for (unsigned int b = 0; b < NBH; b++) {
            const Point &x = head.x[b], &v = head.vel[b];
            const double row[6] = {x.x(), x.y(), x.z(), v.x(), v.y(), v.z()};
            std::memcpy(saved[b], row, sizeof(row));
        }
        State tail, dropped;
        for (unsigned int b = 0; b < NBH; b++) {
            tail.x[b] = dropped.x[b] =
                Point(saved[b][0], saved[b][1], saved[b][2]);
            tail.vel[b] = Point(saved[b][3], saved[b][4], saved[b][5]);
        }
        tail.hasVel = savedHasVel;
        for (unsigned int i = split; i < n; i++) {
            track(g, tail, dt, true);
            track(g, dropped, dt, true);
        }
        check(same_bits(tail.x, whole.x), "restart with velocity: bitwise");
        check(!same_bits(dropped.x, whole.x),
              "restart without velocity: differs");
    }

    // the call without velocity is forward Euler to the last bit
    {
        State s = initial_state();
        Point ref[NBH];
        for (unsigned int b = 0; b < NBH; b++) ref[b] = s.x[b];
        bool same = true;
        for (unsigned int i = 0; i < 20; i++) {
            track(g, s, T_END / 20, false);
            inline_euler(g, ref, T_END / 20);
            same = same && same_bits(s.x, ref);
        }
        check(same, "null arguments: bitwise forward Euler");
    }

    int global = 0;
    MPI_Allreduce(&failures, &global, 1, MPI_INT, MPI_MAX, comm);
    if (!rank)
        std::printf("testPunctureTracker np %d: %s\n", npes,
                    global ? "FAIL" : "PASS");
    delete[] beta;
    delete g.mesh;
    MPI_Finalize();
    return global ? 1 : 0;
}
