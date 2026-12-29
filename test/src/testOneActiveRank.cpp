// Oracle: with one active rank there is nothing to exchange, so every ghost
// call leaves the vector as it is; moving to a mesh on all ranks keeps a
// quadratic to roundoff. Catches: reading the scatter maps, which are built
// only for two or more active ranks. Usage: mpirun -np <n >= 2> testOneActiveRank

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include "TreeNode.h"
#include "dendro.h"
#include "mesh.h"
#include "meshUtils.h"
#include "octUtils.h"
#include "odaUtils.h"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, npes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &npes);
    if (npes < 2) {
        std::fprintf(stderr, "usage: mpirun -np <n >= 2> %s\n", argv[0]);
        MPI_Abort(comm, 2);
    }
    m_uiMaxDepth              = 6;
    const unsigned int eOrder = 6, dof = 2;
    _InitializeHcurve(m_uiDim);

    std::vector<ot::TreeNode> octree;
    if (!rank) {  // uniform level 3, in mesh order
        std::vector<ot::TreeNode> regular;
        createRegularOctree(regular, 3, m_uiDim, m_uiMaxDepth, MPI_COMM_SELF);
        ot::Mesh* mesh = ot::createMesh(regular.data(), regular.size(), eOrder,
                                        MPI_COMM_SELF);
        octree         = mesh->getAllElements();
        delete mesh;
    }
    ot::Mesh* one = new ot::Mesh(octree, 1, eOrder, 1, comm);

    const std::function<void(double, double, double, double*)> f =
        [](double x, double y, double z, double* v) {
            const double L = 1u << m_uiMaxDepth;
            x /= L, y /= L, z /= L;
            v[0] = 1.0 + x * x - 2.0 * y * z;
            v[1] = 2.0 - y * y + 3.0 * x * z;
        };
    int failures = 0;
    auto check   = [&](bool ok, const char* what) {
        int bad = !ok;
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, comm);
        if (!rank) std::printf("%s %s\n", bad ? "FAIL" : "ok  ", what);
        if (bad) failures++;
    };
    check(one->isActive() == (rank == 0), "only rank 0 is active");
    check(one->getGhostExcgTotalSendNodeCount() == 0 &&
              one->getGhostExcgTotalRecvNodeCount() == 0,
          "nothing to send or receive");

    double* u = one->createCGVector<double>(f, dof);
    const std::vector<double> before(
        u, u + (u ? one->getDegOfFreedom() * dof : 0));
    auto unchanged = [&]() {
        return std::equal(before.begin(), before.end(), u);
    };

    std::vector<ot::AsyncExchangeContex> ctx;
    ot::alloc_mpi_ctx<double>(one, ctx, dof, 1);
    one->readFromGhostBegin(ctx[0], u, dof);
    one->readFromGhostEnd(ctx[0], u, dof);
    ot::dealloc_mpi_ctx<double>(one, ctx, dof, 1);
    check(unchanged(), "ghost read, caller's context");

    one->readFromGhostBegin(u, dof);
    one->readFromGhostEnd(u, dof);
    check(unchanged(), "ghost read");

    one->writeFromGhostBegin(u, dof);
    one->writeFromGhostEnd(u, ot::GWMode::ACCUMILATE, dof);
    check(unchanged(), "ghost write");

    std::vector<double> perElement(
        one->isActive() ? one->getAllElements().size() * dof : 0, 1.0);
    one->readFromGhostBeginElementVec(perElement.data(), dof);
    one->readFromGhostEndElementVec(perElement.data(), dof);
    check(std::all_of(perElement.begin(), perElement.end(),
                      [](double v) { return v == 1.0; }),
          "ghost read, element vector");

    std::vector<DendroIntL> globalId, rankOffset;
    DendroIntL nGlobal = 0;
    ot::computeLocalToGlobalNodalMap(one, globalId, nGlobal, rankOffset);
    bool numbered = !one->isActive() || nGlobal == one->getNumLocalMeshNodes();
    for (size_t n = 0; n < globalId.size(); n++)
        numbered = numbered && globalId[n] == (DendroIntL)n;
    check(numbered, "global node numbers");

    if (one->isActive())
        one->setMeshRefinementFlags(std::vector<unsigned int>(
            one->getNumLocalMeshElements(), OCT_NO_CHANGE));
    ot::Mesh* all = one->ReMesh(1);
    int active = all->isActive(), nActive = 0;
    MPI_Allreduce(&active, &nActive, 1, MPI_INT, MPI_SUM, comm);
    check(nActive == npes, "the next mesh uses every rank");

    double* moved = all->createCGVector<double>(0.0, dof);
    one->interGridTransfer(u, moved, all, ot::INTERGRID_TRANSFER_MODE::INJECTION,
                           dof);
    double* want = all->createCGVector<double>(f, dof);
    double err   = 0.0;
    if (all->isActive())
        for (unsigned int v = 0; v < dof; v++)
            for (unsigned int n = all->getNodeLocalBegin();
                 n < all->getNodeLocalEnd(); n++) {
                const size_t i = v * all->getDegOfFreedom() + n;
                const double d = std::fabs(moved[i] - want[i]);
                err            = std::max(err, std::isfinite(d) ? d : HUGE_VAL);
            }
    // absolute; the fields are of order 1
    check(err < 1e-12, "fields on the next mesh");

    if (!rank)
        std::printf("testOneActiveRank np %d: %s\n", npes,
                    failures ? "FAIL" : "PASS");
    delete[] u;
    delete[] moved;
    delete[] want;
    delete one;
    delete all;
    MPI_Finalize();
    return failures ? 1 : 0;
}
