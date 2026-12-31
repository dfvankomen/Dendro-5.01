// A horizon that diverges at the given CFL factor must be found at a smaller
// one, which the next find, also after a restart, starts from. Oracle: horizon
// area of Kerr, M = 0.96, a/M = 0.62, in Kerr-Schild coordinates scaled by 1/2.
// CITE: Cook 2000, doi:10.12942/lrr-2000-5
// Usage: testAehCflRetry [maxDepth=7]; exit code 0 = pass.

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "aeh_bhahaha.h"
#include "json.hpp"
#include "mesh.h"
#include "meshUtils.h"
#include "octUtils.h"

namespace {

constexpr double L = 4.0;  // domain [-L, L]^3
constexpr double M = 0.96, A = 0.62 * M, SCALE = 2.0;

using V3  = std::array<double, 3>;
using M33 = std::array<V3, 3>;

struct Slice {
    M33 g;       // lower
    V3 beta;     // lower
    double alp;
};

Slice kerr_schild(const V3& p) {
    const double x = SCALE * p[0], y = SCALE * p[1], z = SCALE * p[2];
    const double q = x * x + y * y + z * z - A * A;
    // floored deep inside the horizon (r = 1.7), which hides the ring singularity
    const double r2 =
        std::max(0.5 * (q + std::sqrt(q * q + 4.0 * A * A * z * z)), 0.25);
    const double r = std::sqrt(r2);
    const double H = M * r * r2 / (r2 * r2 + A * A * z * z);
    const V3 l     = {(r * x + A * y) / (r2 + A * A),
                      (r * y - A * x) / (r2 + A * A), z / r};
    Slice s;
    for (int i = 0; i < 3; i++) {
        s.beta[i] = SCALE * 2.0 * H * l[i];
        for (int j = 0; j < 3; j++)
            s.g[i][j] = SCALE * SCALE * ((i == j) + 2.0 * H * l[i] * l[j]);
    }
    s.alp = 1.0 / std::sqrt(1.0 + 2.0 * H);
    return s;
}

M33 inverse(const M33& g) {
    M33 u;
    double det = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
            const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            u[j][i] = g[i1][j1] * g[i2][j2] - g[i1][j2] * g[i2][j1];
        }
    for (int j = 0; j < 3; j++) det += g[0][j] * u[j][0];
    for (auto& row : u)
        for (double& v : row) v /= det;
    return u;
}

// gxx..gzz, Kxx..Kzz of the stationary slice: K_ij = D_(i beta_j) / alpha
void metric_at(const V3& p, double* out) {
    constexpr double h    = 2.0e-3;
    constexpr double c[3] = {0.75, -0.15, 1.0 / 60.0};
    const Slice s         = kerr_schild(p);
    const M33 u           = inverse(s.g);
    std::array<M33, 3> dg{};
    M33 db{};
    for (int k = 0; k < 3; k++)
        for (int m = 1; m <= 3; m++)
            for (const int sgn : {-1, 1}) {
                V3 q = p;
                q[k] += sgn * m * h;
                const Slice t  = kerr_schild(q);
                const double w = sgn * c[m - 1] / h;
                for (int i = 0; i < 3; i++) {
                    db[k][i] += w * t.beta[i];
                    for (int j = 0; j < 3; j++) dg[k][i][j] += w * t.g[i][j];
                }
            }
    int n = 0;
    for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++) {
            double k2 = db[i][j] + db[j][i];
            for (int k = 0; k < 3; k++)
                for (int l = 0; l < 3; l++)
                    k2 -= u[k][l] * (dg[i][l][j] + dg[j][l][i] - dg[l][i][j]) *
                          s.beta[k];
            out[n]     = s.g[i][j];
            out[n + 6] = k2 / (2.0 * s.alp);
            n++;
        }
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, npes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &npes);

    m_uiMaxDepth              = (argc > 1) ? std::atoi(argv[1]) : 7;
    const unsigned int eOrder = 6;
    _InitializeHcurve(m_uiDim);

    // finest over the search sphere
    const double sc = 2.0 * L / (double)(1u << m_uiMaxDepth);
    std::vector<ot::TreeNode> oct, tmp;
    createRegularOctree(oct, 3, m_uiDim, m_uiMaxDepth, comm);
    for (unsigned int lev = 3; lev < m_uiMaxDepth - 2; lev++) {
        tmp.clear();
        for (const ot::TreeNode& t : oct) {
            const double sz = (t.maxX() - t.minX()) * sc;
            const double cx = 0.5 * (t.minX() + t.maxX()) * sc - L;
            const double cy = 0.5 * (t.minY() + t.maxY()) * sc - L;
            const double cz = 0.5 * (t.minZ() + t.maxZ()) * sc - L;
            if (t.getLevel() == lev && std::hypot(cx, cy, cz) < 1.6 + sz)
                t.addChildren(tmp);
            else
                tmp.push_back(t);
        }
        std::swap(oct, tmp);
    }
    ot::Mesh* mesh = ot::createMesh(oct.data(), oct.size(), eOrder, comm, 0);
    mesh->setDomainBounds(Point(-L, -L, -L), Point(L, L, L));

    constexpr int NV = 12;
    std::function<void(double, double, double, double*)> f =
        [](double x, double y, double z, double* v) {
            metric_at({x, y, z}, v);
        };
    double* metric = mesh->createCGVector<double>(f, NV);
    if (mesh->isActive()) {
        mesh->readFromGhostBegin(metric, NV);
        mesh->readFromGhostEnd(metric, NV);
    }

    const double top             = (double)(1u << m_uiMaxDepth);
    const Point grid_limits[2]   = {Point(0.0, 0.0, 0.0), Point(top, top, top)};
    const Point domain_limits[2] = {Point(-L, -L, -L), Point(L, L, L)};
    constexpr double CFL         = 0.95;
    const auto make_finder       = [&](double cfl, double r_search,
                                       unsigned int n = 1) {
        return dendro_aeh::AEH_BHaHAHA(
            n, false, std::vector<double>(n, 0.0), std::vector<double>(n, 0.0),
            std::vector<double>(n, 0.0), 3, std::vector<double>(n, 1.0),
            std::vector<double>(n, cfl), std::vector<int>(n, 2000),
            std::vector<double>(n, 1.0e-5), std::vector<double>(n, 1.0e-3), {},
            {}, std::vector<double>(n, r_search), std::vector<int>(n, 63), 32,
            64, "./", {}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
            [](const std::vector<double>& in) { return in; }, grid_limits,
            domain_limits, /*file_output_freq*/ 0);
    };
    auto aeh = make_finder(CFL, 1.5);

    std::vector<const double*> v(NV);
    for (int i = 0; i < NV; i++)
        v[i] = metric + (size_t)i * mesh->getDegOfFreedom();

    int failures = 0;
    auto check   = [&](bool ok, const char* what) {
        if (ok) return;
        printf("  FAIL (rank %d): %s\n", rank, what);
        failures++;
    };
    const double exact = 8.0 * M_PI * M * (M + std::sqrt(M * M - A * A));
    if (npes > 3) {
        // only here can the rank that writes the checkpoint have been idle at
        // the last find. Horizon 1's owner on the grown mesh was idle too
        constexpr unsigned int NH = 3;
        ot::Mesh* few = ot::createMesh(oct.data(), oct.size(), eOrder, comm, 0,
                                       ot::SM_TYPE::FDM, /*grain_sz*/ 1u << 30);
        few->setDomainBounds(Point(-L, -L, -L), Point(L, L, L));
        double* few_metric = few->createCGVector<double>(f, NV);
        auto grown         = make_finder(CFL, 1.5, NH);
        if (few->isActive()) {
            few->readFromGhostBegin(few_metric, NV);
            few->readFromGhostEnd(few_metric, NV);
            for (int i = 0; i < NV; i++)
                v[i] = few_metric + (size_t)i * few->getDegOfFreedom();
            grown.find_horizons(few, v.data(), 0, 0.0);
            for (unsigned int h = 0; h < NH; h++)
                check(grown.get_cfl_factor(h) == 0.5 * CFL,
                      "find did not need the smaller CFL factor");
        }
        check(mesh->isActive(), "a rank is idle at the checkpoint");
        if (mesh->isActive()) {
            if (mesh->getMPIRank() ==
                dendro_aeh::AEH_BHaHAHA::checkpoint_root_rank(
                    mesh->getMPICommSize()))
                check(!few->isActive(), "writer was not idle at the find");
            const std::string fn = "testAehCflRetry_idle.json";
            check(grown.create_checkpoint(mesh, fn) == 0,
                  "checkpoint not written");
            MPI_Barrier(mesh->getMPICommunicator());
            auto restarted = make_finder(CFL, 1.5, NH);
            restarted.restore_checkpoint(mesh, fn);
            for (unsigned int h = 0; h < NH; h++) {
                if (!rank)
                    printf("horizon %u: restored CFL factor %g\n", h,
                           restarted.get_cfl_factor(h));
                check(restarted.get_cfl_factor(h) == 0.5 * CFL,
                      "smaller CFL factor lost: the writer was idle");
            }
            MPI_Barrier(mesh->getMPICommunicator());
            if (!rank) std::remove(fn.c_str());
        }
        few->destroyVector(few_metric);
        delete few;
    } else if (mesh->isActive()) {
        for (const int step : {0, 1}) {
            aeh.find_horizons(mesh, v.data(), step, (double)step);
            check(aeh.horizon_found(0), "horizon not found");
            const double err = aeh.get_area(0) / exact - 1.0;
            if (!rank) printf("find %d: relative area error %.2e\n", step, err);
            // relative; the mesh's interpolation error sets it
            check(std::fabs(err) < 1.0e-3, "wrong area");
            // still CFL/2 after the second find: it did not fail first
            check(aeh.get_cfl_factor(0) == 0.5 * CFL,
                  "smaller CFL factor not kept on every rank");
        }
        // a sphere the horizon (radius 0.87) does not fit in: both tries fail
        auto small = make_finder(CFL, 0.6);
        small.find_horizons(mesh, v.data(), 0, 0.0);
        check(!small.horizon_found(0), "horizon reported where there is none");
        check(small.get_cfl_factor(0) == CFL, "factor of a failed find kept");

        // a restart starts from the factor the run had reached
        MPI_Comm active      = mesh->getMPICommunicator();
        // ctest may run the one-rank and two-rank tests at the same time
        const std::string fn = "testAehCflRetry_" +
                               std::to_string(mesh->getMPICommSize()) + ".json";
        aeh.create_checkpoint(mesh, fn);
        MPI_Barrier(active);
        auto restarted = make_finder(CFL, 1.5);
        restarted.restore_checkpoint(mesh, fn);
        check(restarted.get_cfl_factor(0) == 0.5 * CFL,
              "smaller CFL factor lost in the restart");
        aeh.find_horizons(mesh, v.data(), 2, 2.0);
        restarted.find_horizons(mesh, v.data(), 2, 2.0);
        check(restarted.get_horizon_qoi(0).t == 2.0,
              "horizon not found after the restart");
        // the thread count alone changed the area by 4e-15, relative
        check(
            std::fabs(restarted.get_area(0) / aeh.get_area(0) - 1.0) < 1.0e-12,
            "restarted run found another area");

        auto lowered = make_finder(0.25 * CFL, 1.5);
        lowered.restore_checkpoint(mesh, fn);
        check(lowered.get_cfl_factor(0) == 0.25 * CFL,
              "checkpoint raised a factor lowered in the parameters");

        // a factor that was never halved is the parameter's, so a restart with
        // another parameter takes that one
        const std::string fn_raise = "raise_" + fn;
        auto unhalved              = make_finder(0.25 * CFL, 1.5);
        unhalved.create_checkpoint(mesh, fn_raise);
        MPI_Barrier(active);
        auto raised = make_finder(CFL, 1.5);
        raised.restore_checkpoint(mesh, fn_raise);
        check(raised.get_cfl_factor(0) == CFL,
              "checkpoint without a halving lowered the parameter's factor");
        MPI_Barrier(active);
        if (!rank) std::remove(fn_raise.c_str());

        MPI_Barrier(active);
        if (!rank) {
            nlohmann::json j;
            std::ifstream(fn) >> j;
            j.erase("CFL_FACTOR");
            std::ofstream(fn) << j;
        }
        MPI_Barrier(active);
        auto older = make_finder(CFL, 1.5);
        older.restore_checkpoint(mesh, fn);
        check(older.get_cfl_factor(0) == CFL,
              "older checkpoint must leave the parameter's factor");
        MPI_Barrier(active);
        if (!rank) std::remove(fn.c_str());
    }

    int failures_g = 0;
    MPI_Allreduce(&failures, &failures_g, 1, MPI_INT, MPI_SUM, comm);
    if (!rank) printf("testAehCflRetry: %s\n", failures_g ? "FAIL" : "PASS");
    mesh->destroyVector(metric);
    delete mesh;
    MPI_Finalize();
    return failures_g ? 1 : 0;
}
