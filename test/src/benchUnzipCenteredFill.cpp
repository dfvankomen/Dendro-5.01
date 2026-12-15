/**
 * @file benchUnzipCenteredFill.cpp
 * @brief Unzip time with the centered fill off and on, one binary, same mesh.
 * Usage: benchUnzipCenteredFill [maxDepth] [waveletTol] [eOrder] [dof] [iters]; DENDRO_CF_BENCH_DUMP=<file> dumps the fill
 */
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "dendro.h"
#include "mesh.h"
#include "meshUtils.h"
#include "octUtils.h"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    _InitializeHcurve(m_uiDim);
    m_uiMaxDepth              = (argc > 1) ? std::atoi(argv[1]) : 8;
    const double tol          = (argc > 2) ? std::atof(argv[2]) : 1e-4;
    const unsigned int eOrder = (argc > 3) ? std::atoi(argv[3]) : 6;
    const unsigned int dof    = (argc > 4) ? std::atoi(argv[4]) : 24;
    const int iters           = (argc > 5) ? std::atoi(argv[5]) : 10;
    const double scale        = 1.0 / (double)(1u << m_uiMaxDepth);

    // two bumps, like a binary: many 2:1 faces
    std::function<double(double, double, double)> fn = [scale](double x, double y, double z) {
        auto g = [](double dx, double dy, double dz) {
            return std::exp(-400.0 * (dx * dx + dy * dy + dz * dz));
        };
        x *= scale, y *= scale, z *= scale;
        return g(x - 0.4, y - 0.5, z - 0.5) + g(x - 0.6, y - 0.5, z - 0.5);
    };
    std::vector<ot::TreeNode> oct;
    function2Octree(fn, oct, m_uiMaxDepth, tol, eOrder, MPI_COMM_WORLD);
    ot::Mesh* mesh = ot::createMesh(oct.data(), oct.size(), eOrder, MPI_COMM_WORLD, 1,
                                    ot::SM_TYPE::FDM, DENDRO_DEFAULT_GRAIN_SZ, 0.1,
                                    DENDRO_DEFAULT_SF_K);
    mesh->setDomainBounds(Point(0.0, 0.0, 0.0), Point(1.0, 1.0, 1.0));
    std::function<void(double, double, double, double*)> f =
        [dof](double x, double y, double z, double* v) {
            for (unsigned int d = 0; d < dof; d++) v[d] = std::sin(3 * x + d) * std::cos(2 * y - z);
        };
    double* u  = mesh->createCGVector<double>(f, dof);
    double* uz = mesh->createUnZippedVector<double>(dof);
    mesh->readFromGhostBegin(u, dof);
    mesh->readFromGhostEnd(u, dof);

    double tPlan = MPI_Wtime();
    mesh->unzip(u, uz, dof);  // builds the plan
    tPlan        = MPI_Wtime() - tPlan;
    auto printBuild = [&](const char* tag) {
        const double* b = mesh->getCenteredFillBuildTimes();
        if (!rank)
            std::printf("plan build %s: total %.4f | setup %.4f sources %.4f solve+emit %.4f "
                        "gather-conv %.4f (probe+hang %.4f) shrink+runs %.4f sorts %.4f\n",
                        tag, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    };
    printBuild("first (cold)");
    // a warm rebuild reuses cached hanging patterns; its fill must match the cold one bit for bit
    auto hashOn = [&]() {
        mesh->setUnzipCenteredFill(1);
        mesh->unzip(u, uz, dof);
        const std::size_t n    = (std::size_t)mesh->getDegOfFreedomUnZip() * dof;
        const unsigned char* b = (const unsigned char*)uz;
        unsigned long long h   = 1469598103934665603ull;
        for (std::size_t i = 0; i < n * sizeof(double); i++) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    };
    const unsigned long long hCold = hashOn();
    for (int r = 0; r < 3; r++) mesh->buildCenteredFillPlan();
    printBuild("rebuild (warm)");
    int bad = hashOn() != hCold;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad) {
        if (!rank) std::printf("FAIL: warm-cache plan changes the fill\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    double t[2]  = {0, 0};
    for (int rep = 0; rep < 2; rep++)  // off, on, off, on: warm both
        for (int on = 0; on < 2; on++) {
            mesh->setUnzipCenteredFill(on);
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            for (int it = 0; it < iters; it++) mesh->unzip(u, uz, dof);
            MPI_Barrier(MPI_COMM_WORLD);
            if (rep) t[on] = (MPI_Wtime() - t0) / iters;
        }
    const std::vector<unsigned long> st = mesh->getCenteredFillStats();
    if (!rank)
        std::printf("plan: targets %lu sweeps %lu gathers unzip %lu zipped %lu hanging %lu "
                    "hanging terms %lu runs %lu | unzip slots %lld\n",
                    st[0], st[1], st[2], st[3], st[4], st[5], st[6],
                    (long long)mesh->getDegOfFreedomUnZip());
    if (!rank)
        std::printf("blocks %zu elements %u eOrder %u dof %u: unzip off %.4f s on %.4f s "
                    "(+%.1f%%), first unzip incl. plan %.3f s\n",
                    mesh->getLocalBlockList().size(), mesh->getNumLocalMeshElements(), eOrder,
                    dof, t[0], t[1], 100.0 * (t[1] / t[0] - 1.0), tPlan);
    // DENDRO_CF_BENCH_DUMP=<file>: fill-on unzip output (raw doubles), FNV-1a hash printed
    if (const char* dump = std::getenv("DENDRO_CF_BENCH_DUMP")) {
        const unsigned long long h = hashOn();
        const std::size_t n        = (std::size_t)mesh->getDegOfFreedomUnZip() * dof;
        if (!rank) std::printf("unzip hash %016llx\n", h);
        std::string fn = std::string(dump) + "." + std::to_string(rank);
        if (FILE* fp = std::fopen(fn.c_str(), "wb")) {
            std::fwrite(uz, sizeof(double), n, fp);
            std::fclose(fp);
        }
    }
    delete[] u;
    delete[] uz;
    delete mesh;
    MPI_Finalize();
    return 0;
}
