// Oracle: n steps of a pseudo-evolution that feeds every unzipped value back
// into u end bit-identical through Mesh::unzip and unzip_scatter_batch_ref.
// Catches: Mesh::unzip (the path solvers call) differing from the reference by
// any bit; testUnzipPlanExact gates unzip_scatter_batch, not unzip itself.
// Usage: testStabilityEvolution maxDepth wavelet_tol partition_tol eleOrder ...

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "TreeNode.h"
#include "dendro.h"
#include "mesh.h"
#include "meshTestUtils.h"
#include "meshUtils.h"
#include "mpi.h"
#include "profiler.h"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, npes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &npes);

    if (argc < 6) {
        if (!rank)
            std::fprintf(
                stderr,
                "Usage: %s maxDepth wavelet_tol partition_tol eleOrder "
                "n_steps [n_vars=24] [dt=1e-6]\n",
                argv[0]);
        MPI_Abort(comm, 1);
    }

    m_uiMaxDepth         = std::atoi(argv[1]);
    double wavelet_tol   = std::atof(argv[2]);
    double partition_tol = std::atof(argv[3]);
    unsigned int eOrder  = (unsigned int)std::atoi(argv[4]);
    unsigned int n_steps = (unsigned int)std::atoi(argv[5]);
    unsigned int n_vars  = (argc > 6) ? (unsigned int)std::atoi(argv[6]) : 24u;
    double dt            = (argc > 7) ? std::atof(argv[7]) : 1e-6;

#if defined(DENDRO_UNZIP_SCATTER_FAST)
    const char* fast_tag = "SCATTER_FAST=ON";
#else
    const char* fast_tag = "SCATTER_FAST=OFF";
#endif
#if defined(DENDRO_TENSOR_SIMD)
    const char* simd_tag = "TENSOR_SIMD=ON";
#else
    const char* simd_tag = "TENSOR_SIMD=OFF";
#endif
#if defined(DENDRO_UNZIP_OMP)
    const char* omp_tag = "OMP=ON";
#else
    const char* omp_tag = "OMP=OFF";
#endif

    if (!rank) {
        std::printf(
            "testStabilityEvolution [%s %s %s] maxDepth=%d "
            "wavelet_tol=%g partition_tol=%g eleOrder=%u n_steps=%u "
            "n_vars=%u dt=%g\n",
            fast_tag, simd_tag, omp_tag, m_uiMaxDepth, wavelet_tol,
            partition_tol, eOrder, n_steps, n_vars, dt);
    }

    _InitializeHcurve(m_uiDim);

    const double d_min = -10.0;
    const double d_max = 10.0;
    Point pt_min(d_min, d_min, d_min);
    Point pt_max(d_max, d_max, d_max);

    // Initial condition: smooth Gaussian-sum (same as the other benches).
    std::function<void(double, double, double, double*)> func =
        [](double x, double y, double z, double* var) {
            const double ca[] = {-2.0, 0.0, 0.0};
            const double cb[] = {2.0, 0.0, 0.0};
            const double rra  = (x - ca[0]) * (x - ca[0]) +
                                (y - ca[1]) * (y - ca[1]) +
                                (z - ca[2]) * (z - ca[2]);
            const double rrb  = (x - cb[0]) * (x - cb[0]) +
                                (y - cb[1]) * (y - cb[1]) +
                                (z - cb[2]) * (z - cb[2]);
            var[0]            = std::exp(-rra) + std::exp(-rrb);
        };
    std::function<double(double, double, double)> fr = [func, d_min, d_max](
                                                           double x, double y,
                                                           double z) {
        const double xx = (x / (1u << m_uiMaxDepth)) * (d_max - d_min) + d_min;
        const double yy = (y / (1u << m_uiMaxDepth)) * (d_max - d_min) + d_min;
        const double zz = (z / (1u << m_uiMaxDepth)) * (d_max - d_min) + d_min;
        double v;
        func(xx, yy, zz, &v);
        return v;
    };

    std::vector<ot::TreeNode> tmpNodes;
    function2Octree(fr, tmpNodes, m_uiMaxDepth, wavelet_tol, eOrder, comm);
    ot::Mesh* mesh = ot::createMesh(
        tmpNodes.data(), tmpNodes.size(), eOrder, comm, 1, ot::SM_TYPE::FDM,
        DENDRO_DEFAULT_GRAIN_SZ, partition_tol, DENDRO_DEFAULT_SF_K);
    mesh->setDomainBounds(pt_min, pt_max);

    const size_t cgSz = mesh->getDegOfFreedom();
    const size_t unSz = mesh->getDegOfFreedomUnZip();

    if (!rank) std::printf("mesh: cgSz=%zu unSz=%zu\n", cgSz, unSz);

    double* u          = mesh->createCGVector<double>(func, 1);
    double* u_unzip    = mesh->createUnZippedVector<double>(1);

    auto compute_norms = [&](const double* v, const char* label) {
        double l1 = 0, l2sq = 0, linf = 0, checksum = 0;
        for (size_t i = 0; i < cgSz; i++) {
            const double a = std::fabs(v[i]);
            l1 += a;
            l2sq += v[i] * v[i];
            if (a > linf) linf = a;
            checksum += v[i] * (double)((int64_t)i + 1);  // index-weighted sum
        }
        // Reduce across ranks if MPI > 1.
        if (npes > 1) {
            double g_l1, g_l2sq, g_linf, g_checksum;
            MPI_Reduce(&l1, &g_l1, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
            MPI_Reduce(&l2sq, &g_l2sq, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
            MPI_Reduce(&linf, &g_linf, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
            MPI_Reduce(&checksum, &g_checksum, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
            l1       = g_l1;
            l2sq     = g_l2sq;
            linf     = g_linf;
            checksum = g_checksum;
        }
        if (rank == 0) {
            std::printf(
                "[%s] L1=%23.17e L2=%23.17e Linf=%23.17e "
                "checksum=%23.17e\n",
                label, l1, std::sqrt(l2sq), linf, checksum);
        }
    };

    compute_norms(u, "init");

    // Each step feeds the sum of every unzipped value back into the state, so
    // one differing bit anywhere in the unzip output changes the final state.
    auto evolve = [&](double* state, bool reference) {
        for (unsigned int step = 0; step < n_steps; step++) {
            // Simulate BSSN's per-RK-substage pattern: n_vars dof=1 unzips.
            for (unsigned int v = 0; v < n_vars; v++) {
                mesh->readFromGhostBegin(state, 1);
                mesh->readFromGhostEnd(state, 1);
                std::memset(u_unzip, 0, unSz * sizeof(double));
                if (reference) {
                    const double* in[1] = {state};
                    double* out[1]      = {u_unzip};
                    mesh->unzip_scatter_batch_ref(in, out, 1);
                } else {
                    mesh->unzip(state, u_unzip, 1);
                }

                // Local-only sum over unzipped values (this rank's portion).
                double local_sum = 0;
                for (size_t i = 0; i < unSz; i++) local_sum += u_unzip[i];

                // Deterministic small nudge that mixes unzipped state back.
                const double coef = dt * 1.0e-3 / (double)(cgSz + 1);
                for (size_t i = 0; i < cgSz; i++) state[i] += coef * local_sum;
            }
        }
    };
    double* u_ref = mesh->createCGVector<double>(func, 1);
    std::memcpy(u_ref, u, cgSz * sizeof(double));
    profiler_t t_step;
    t_step.start();
    evolve(u, false);
    t_step.stop();
    evolve(u_ref, true);

    if (rank == 0) {
        std::printf("evolved %u steps (%u vars/step) in %.3f sec\n", n_steps,
                    n_vars, t_step.seconds);
    }
    compute_norms(u, "final");
    compute_norms(u_ref, "final (reference unzip)");
    long long differ = 0, differ_g = 0;
    for (size_t i = 0; i < cgSz; i++)
        if (std::memcmp(&u[i], &u_ref[i], sizeof(double))) differ++;
    MPI_Allreduce(&differ, &differ_g, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if (!rank)
        std::printf("testStabilityEvolution: %lld value(s) differ from the "
                    "reference unzip: %s\n",
                    differ_g, differ_g ? "FAIL" : "PASS");

    mesh->destroyVector(u_ref);
    mesh->destroyVector(u);
    mesh->destroyVector(u_unzip);
    delete mesh;
    MPI_Finalize();
    return differ_g ? 1 : 0;
}
