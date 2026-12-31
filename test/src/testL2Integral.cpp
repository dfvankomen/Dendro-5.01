// calculateL2FullMeshIntegration against known integrals on a mesh with hanging
// nodes, at element orders 4, 6 and 8: a polynomial, whose square a sum over
// nodal squares gets wrong, and one node with a negative collapsed weight at
// order 8, where that sum is negative and its root is NaN.
// Usage: mpirun -np <n> testL2Integral [grain, large = inactive ranks]

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "TreeNode.h"
#include "dendro.h"
#include "mesh.h"
#include "meshUtils.h"

// level 2, with one octant refined
static ot::Mesh* makeMesh(MPI_Comm comm, unsigned int order,
                          unsigned int grain) {
    std::vector<ot::TreeNode> leaves;
    int rank;
    MPI_Comm_rank(comm, &rank);
    const unsigned int h = 1u << (m_uiMaxDepth - 2);
    if (!rank)
        for (unsigned int k = 0; k < 4; k++)
            for (unsigned int j = 0; j < 4; j++)
                for (unsigned int i = 0; i < 4; i++) {
                    ot::TreeNode t(i * h, j * h, k * h, 2, m_uiDim,
                                   m_uiMaxDepth);
                    if (i < 2 && j < 2 && k < 2)
                        t.addChildren(leaves);
                    else
                        leaves.push_back(t);
                }
    ot::Mesh* m =
        ot::createMesh(leaves.data(), leaves.size(), order, comm, 0,
                       ot::SM_TYPE::FDM, grain, 0.1, DENDRO_DEFAULT_SF_K);
    m->setDomainBounds(Point(0, 0, 0), Point(1, 2, 3));  // volume 6
    return m;
}

// f(element, i, j, k) at the owned nodes; ghosts stay NaN, the integral has to
// exchange them
template <typename F>
static std::vector<double> fill(const ot::Mesh* m, unsigned int order, F f) {
    std::vector<double> v(m->getDegOfFreedom(), NAN);
    const unsigned int n = order + 1;
    for (unsigned int c = m->getNodeLocalBegin(); c < m->getNodeLocalEnd();
         c++) {
        const unsigned int dg  = m->getCG2DGMap()[c];
        const unsigned int loc = dg % m->getNumNodesPerElement();
        v[c] = f(m->getAllElements()[dg / m->getNumNodesPerElement()], loc % n,
                 loc / n % n, loc / (n * n));
    }
    return v;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, np;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &np);
    m_uiMaxDepth             = 6;
    const unsigned int grain = argc > 1 ? std::atoi(argv[1]) : 10;
    _InitializeHcurve(m_uiDim);

    int ok     = 1;
    auto check = [&](unsigned int order, const char* what, double got,
                     double want) {
        // round-off, 1e-14 measured at order 8; NaN fails
        const bool pass = std::fabs(got - want) <= 1e-12 * want;
        ok &= pass;
        std::printf("  order %u %-22s %.15e (want %.15e): %s\n", order, what,
                    got, want, pass ? "ok" : "FAIL");
    };

    // integral over [-1, 1] of the squared Lagrange basis function of the
    // middle node, from exact rational arithmetic
    const double middle[3]       = {208.0 / 315, 10544.0 / 15015,
                                    32851472.0 / 20675655};
    const unsigned int orders[3] = {4, 6, 8};
    for (int o = 0; o < 3; o++) {
        const unsigned int p = orders[o];
        ot::Mesh* m          = makeMesh(comm, p, grain);
        int act = m->isActive(), nAct = 0;
        MPI_Allreduce(&act, &nAct, 1, MPI_INT, MPI_SUM, comm);
        if (!rank && !o) std::printf("active ranks: %d of %d\n", nAct, np);
        if (m->isActive()) {
            // x^p y^2 z on the unit cube
            auto poly = [&](const ot::TreeNode& t, int i, int j, int k) {
                const double s = 1.0 / (1u << m_uiMaxDepth);
                const double h =
                    (double)(1u << (m_uiMaxDepth - t.getLevel())) / p;
                const double y = s * (t.getY() + j * h);
                return std::pow(s * (t.getX() + i * h), p) * y * y * s *
                       (t.getZ() + k * h);
            };
            // the middle node of the last octant, which is at level 2
            const unsigned int last = 3u << (m_uiMaxDepth - 2);
            auto spike = [&](const ot::TreeNode& t, unsigned int i,
                             unsigned int j, unsigned int k) {
                return t.getX() == last && t.getY() == last &&
                               t.getZ() == last && 2 * i == p && 2 * j == p &&
                               2 * k == p
                           ? 1.0
                           : 0.0;
            };
            std::vector<double> f = fill(m, p, poly), g = fill(m, p, spike);
            std::vector<double> sum(f);
            for (size_t i = 0; i < sum.size(); i++) sum[i] += g[i];

            const double polyWant  = 6.0 / ((2 * p + 1) * 5 * 3);
            const double spikeWant = std::pow(middle[o], 3) * 6 / 512;
            const double got[3]    = {
                ot::calculateL2FullMeshIntegration(m, f.data()),
                ot::calculateL2FullMeshIntegration(m, g.data()),
                ot::calculateL2ErrorFullMeshIntegration(m, sum.data(),
                                                        f.data())};
            if (!m->getMPIRank()) {
                check(p, "polynomial", got[0], polyWant);
                check(p, "one node", got[1], spikeWant);
                check(p, "one node, as an error", got[2], spikeWant);
            }
        }
        delete m;
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!rank)
        std::printf("testL2Integral np %d: %s\n", np, ok ? "PASS" : "FAIL");
    MPI_Finalize();
    return ok ? 0 : 1;
}
