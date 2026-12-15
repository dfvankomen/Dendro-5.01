/**
 * @file testUnzipCenteredFill.cpp
 * @brief DENDRO_UNZIP_CENTERED_FILL on a 2:1 mesh: replaced slots must be exactly the element-interpolated
 * ones (hashed data makes those visible) and equal a tensor Lagrange oracle; dof=2 and batch unzips must match.
 * Usage: testUnzipCenteredFill [maxDepth] [waveletTol] [grain]; DENDRO_CF_TEST_VERBOSE=1 prints per-check detail
 */

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <vector>

#include "TreeNode.h"
#include "dendro.h"
#include "mesh.h"
#include "meshUtils.h"
#include "octUtils.h"

#ifndef DENDRO_UNZIP_CENTERED_FILL
#error "testUnzipCenteredFill needs DENDRO_UNZIP_CENTERED_FILL"
#endif

namespace {

constexpr int DEG = DENDRO_UNZIP_CENTERED_DEGREE;

// hash of the integer node position (units of 1/eOrder octree cells), in [-1, 1)
double gfun(double x, double y, double z, double toLattice) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (double c : {x, y, z}) {
        h ^= (uint64_t)std::llround(c * toLattice) + 0x9E3779B97F4A7C15ull +
             (h << 6) + (h >> 2);
        h ^= h >> 31;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
    }
    h ^= h >> 30;  // final avalanche, else the last coordinate stays nearly linear
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return (double)(h >> 11) / (double)(1ull << 52) - 1.0;
}

// tensor polynomial, degree dp in each variable
double pfun(double x, double y, double z, int dp) {
    const double s = 0.3 + x - 0.6 * y + 0.4 * z;
    double v       = std::pow(s, dp) + std::pow(x, dp) * std::pow(z, dp / 2);
    return v + std::pow(y - 0.2, dp) * std::pow(x + 0.1, dp - 1);
}

// Lagrange weight of node k (nodes s0 + 2j, j = 0..d) at 0
double lw(int s0, int d, int k) {
    double v = 1.0;
    for (int m = 0; m <= d; m++)
        if (m != k) v *= (0.0 - (s0 + 2.0 * m)) / (2.0 * k - 2.0 * m);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    _InitializeHcurve(m_uiDim);

    m_uiMaxDepth             = (argc > 1) ? std::atoi(argv[1]) : 6;
    const double wavelet_tol = (argc > 2) ? std::atof(argv[2]) : 1e-3;
    const double scale       = 1.0 / (double)(1u << m_uiMaxDepth);
    const unsigned int grain =
        (argc > 3) ? std::atoi(argv[3]) : DENDRO_DEFAULT_GRAIN_SZ;
#ifdef DENDRO_UNZIP_CENTERED_EDGES
    const int maxPadAxes = 3;
#else
    const int maxPadAxes = 1;
#endif

    unsigned long long bad = 0;
    for (unsigned int eOrder : {6u, 8u, 10u}) {
        std::function<double(double, double, double)> refine_fn =
            [scale](double x, double y, double z) {
                const double dx = x * scale - 0.5, dy = y * scale - 0.5,
                             dz = z * scale - 0.5;
                return std::exp(-120.0 * (dx * dx + dy * dy + dz * dz));
            };
        std::vector<ot::TreeNode> tmpNodes;
        // high order resolves the bump at the base level; refine harder for a jump
        const double tol = eOrder >= 10 ? wavelet_tol * 1e-3 : wavelet_tol;
        function2Octree(refine_fn, tmpNodes, m_uiMaxDepth, tol, eOrder,
                        MPI_COMM_WORLD);
        ot::Mesh* mesh = ot::createMesh(tmpNodes.data(), tmpNodes.size(),
                                        eOrder, MPI_COMM_WORLD, 1,
                                        ot::SM_TYPE::FDM,
                                        grain, 0.1,
                                        DENDRO_DEFAULT_SF_K);
        if (!mesh->isActive()) {
            delete mesh;
            continue;
        }
        mesh->setDomainBounds(Point(0.0, 0.0, 0.0), Point(1.0, 1.0, 1.0));
        const int dp = std::min<int>(DEG, (int)eOrder);

        const double toLat = eOrder / scale;  // domain coord -> lattice index
        std::function<void(double, double, double, double*)> fg =
            [toLat](double x, double y, double z, double* v) {
                v[0] = gfun(x, y, z, toLat);
            };
        std::function<void(double, double, double, double*)> fp =
            [dp](double x, double y, double z, double* v) {
                v[0] = pfun(x, y, z, dp);
            };
        double* ug = mesh->createCGVector<double>(fg, 1);
        double* up = mesh->createCGVector<double>(fp, 1);
        const DendroIntL unSz = mesh->getDegOfFreedomUnZip();
        std::vector<double> gOff(unSz, 0.0), gOn(unSz, 0.0), pOn(unSz, 0.0), pOff(unSz, 0.0);
        for (double* u : {ug, up}) {
            mesh->readFromGhostBegin(u, 1);
            mesh->readFromGhostEnd(u, 1);
        }
        mesh->setUnzipCenteredFill(false);
        mesh->unzip(ug, gOff.data(), 1);
        mesh->unzip(up, pOff.data(), 1);
        mesh->setUnzipCenteredFill(true);
        mesh->unzip(ug, gOn.data(), 1);
        mesh->unzip(up, pOn.data(), 1);
        // the same fill through dof=2 and the batch paths, bit for bit
        const std::size_t cgSz = mesh->getDegOfFreedom();
        std::vector<double> u2(2 * cgSz), o2(2 * unSz), b0(unSz), b1(unSz),
            r0(unSz), r1(unSz);
        std::memcpy(u2.data(), ug, cgSz * sizeof(double));
        std::memcpy(u2.data() + cgSz, up, cgSz * sizeof(double));
        mesh->unzip(u2.data(), o2.data(), 2);
        const double* ins[2] = {ug, up};
        double* outsB[2]     = {b0.data(), b1.data()};
        double* outsR[2]     = {r0.data(), r1.data()};
        mesh->unzip_scatter_batch(ins, outsB, 2);
        mesh->unzip_scatter_batch_ref(ins, outsR, 2);
        unsigned long pathDiff = 0;
        for (DendroIntL s = 0; s < unSz; s++)
            pathDiff += (o2[s] != gOn[s]) + (o2[unSz + s] != pOn[s]) +
                        (b0[s] != gOn[s]) + (b1[s] != pOn[s]) +
                        (r0[s] != gOn[s]) + (r1[s] != pOn[s]);

        const std::vector<ot::Block>& blks = mesh->getLocalBlockList();
        const ot::TreeNode* pNodes         = mesh->getAllElements().data();
        const bool verbose = std::getenv("DENDRO_CF_TEST_VERBOSE") != nullptr;
        int shown[4] = {0, 0, 0, 0};
        auto show = [&](int cat, const char* what, size_t b, unsigned lev, int i, int j, int k,
                        int pa, double off_, double on_, double g_, double want_) {
            if (!verbose || shown[cat]++ >= 3) return;
            std::printf("  %-9s blk %zu lev %u ijk %d %d %d pad %d |off-g| %.1e |on-off| %.1e want %.4f\n",
                        what, b, lev, i, j, k, pa, std::fabs(off_ - g_), std::fabs(on_ - off_), want_);
        };
        unsigned long polyWrongOff = 0;
        unsigned long nPoly = 0, polyWrong = 0, expected = 0, changed = 0,
                      missed = 0, clobbered = 0, compared = 0, valueWrong = 0;
        double polyWorst = 0, valWorst = 0;

        const double dmax = (double)(1u << m_uiMaxDepth);
        const std::vector<ot::TreeNode>& pNodes_all = mesh->getAllElements();
        unsigned long unknown = 0;
        std::map<unsigned int, std::vector<double>> nodal;  // element -> nodal values
        const unsigned int nPe = mesh->getNumNodesPerElement();
        // field at an octree point on some element's lattice (hanging nodes interpolated)
        auto fieldAt = [&](const double* P, double& v) {
            for (size_t e = 0; e < pNodes_all.size(); e++) {
                const ot::TreeNode& t = pNodes_all[e];
                const double h = (t.maxX() - t.minX()) / (double)eOrder;
                const double mn[3] = {(double)t.minX(), (double)t.minY(), (double)t.minZ()};
                int idx[3];
                bool ok = true;
                for (int a = 0; a < 3 && ok; a++) {
                    const double r = (P[a] - mn[a]) / h;
                    idx[a] = (int)std::lround(r);
                    ok = std::fabs(r - idx[a]) < 1e-9 && idx[a] >= 0 && idx[a] <= (int)eOrder;
                }
                if (!ok) continue;
                auto it = nodal.find((unsigned int)e);
                if (it == nodal.end()) {
                    std::vector<double> nv(nPe);
                    mesh->getElementNodalValues(ug, nv.data(), (unsigned int)e);
                    it = nodal.emplace((unsigned int)e, std::move(nv)).first;
                }
                v = it->second[idx[0] + (eOrder + 1) * (idx[1] + (eOrder + 1) * idx[2])];
                return true;
            }
            return false;
        };
        auto oracle = [&](size_t b, const int* I, const double* X, double hx, double& want) {
            const int PW   = blks[b].get1DPadWidth();
            const int L[3] = {(int)blks[b].getAllocationSzX(), (int)blks[b].getAllocationSzY(),
                              (int)blks[b].getAllocationSzZ()};
            int s0[3], nn[3];
            for (int a = 0; a < 3; a++) {
                const int q = I[a] - PW;
                nn[a] = (q & 1) ? DEG : 0;
                // extra node toward the block: outside, toward it; on a hanging face
                // line, toward the block's middle (ties low)
                const int n = L[a] - 2 * PW;
                const bool up = q < 0 || (q <= n - 1 && 2 * q < n - 1);
                s0[a] = nn[a] ? (up ? -(DEG - 1) : -(DEG + 1)) : 0;
            }
            want = 0.0;
            for (int c = 0; c <= nn[2]; c++)
                for (int bb = 0; bb <= nn[1]; bb++)
                    for (int a = 0; a <= nn[0]; a++) {
                        const int o[3] = {nn[0] ? s0[0] + 2 * a : 0, nn[1] ? s0[1] + 2 * bb : 0,
                                          nn[2] ? s0[2] + 2 * c : 0};
                        const double w = (nn[0] ? lw(s0[0], DEG, a) : 1.0) *
                                         (nn[1] ? lw(s0[1], DEG, bb) : 1.0) *
                                         (nn[2] ? lw(s0[2], DEG, c) : 1.0);
                        int J[3];
                        bool inPad = true;
                        double P[3];
                        for (int d = 0; d < 3; d++) {
                            J[d] = I[d] + o[d];
                            inPad &= J[d] >= 0 && J[d] < L[d];
                            P[d] = X[d] + o[d] * hx;
                            if (P[d] < 0.0 || P[d] > dmax) return false;
                        }
                        double v;
                        if (inPad)
                            v = gOff[blks[b].getOffset() + J[0] + L[0] * (J[1] + L[1] * J[2])];
                        else if (!fieldAt(P, v))
                            return false;
                        want += w * v;
                    }
            return true;
        };
        unsigned int lmin = 99, lmax = 0;
        for (size_t b = 0; b < blks.size(); b++) {
            const unsigned int lv = pNodes[blks[b].getLocalElementBegin()].getLevel();
            lmin = std::min(lmin, lv);
            lmax = std::max(lmax, lv);
        }
        unsigned int lg[2] = {lmin, lmax}, lgo[2];
        // inactive ranks skipped this order: reduce over the active ranks only
        const MPI_Comm acomm = mesh->getMPICommunicator();
        MPI_Allreduce(&lg[0], &lgo[0], 1, MPI_UNSIGNED, MPI_MIN, acomm);
        MPI_Allreduce(&lg[1], &lgo[1], 1, MPI_UNSIGNED, MPI_MAX, acomm);
        if (lgo[0] == lgo[1]) {
            if (!rank) std::printf("eOrder=%u: ERROR mesh is uniform, no 2:1 jump\n", eOrder);
            bad++;
        }
        for (size_t b = 0; b < blks.size(); b++) {
            const unsigned int bLev =
                pNodes[blks[b].getLocalElementBegin()].getLevel();
            const int PW = blks[b].get1DPadWidth();
            const int L[3] = {(int)blks[b].getAllocationSzX(),
                              (int)blks[b].getAllocationSzY(),
                              (int)blks[b].getAllocationSzZ()};
            const DendroIntL off = blks[b].getOffset();
            const double hx = (1u << (m_uiMaxDepth - bLev)) / (double)eOrder;
            const ot::TreeNode bn = blks[b].getBlockNode();
            const double o[3] = {bn.minX() - PW * hx, bn.minY() - PW * hx,
                                 bn.minZ() - PW * hx};
            auto inDom = [&](double v) { return v >= 0.0 && v <= dmax; };

            for (int k = 0; k < L[2]; k++)
                for (int j = 0; j < L[1]; j++)
                    for (int i = 0; i < L[0]; i++) {
                        const int I[3] = {i, j, k};
                        const double X[3] = {o[0] + i * hx, o[1] + j * hx,
                                             o[2] + k * hx};
                        if (!inDom(X[0]) || !inDom(X[1]) || !inDom(X[2]))
                            continue;
                        const DendroIntL s = off + i + L[0] * (j + L[1] * k);
                        // 1. no-regression: element unzip is already exact for these
                        const double pw =
                            pfun(X[0] * scale, X[1] * scale, X[2] * scale, dp);
                        const double pe = std::fabs(pOn[s] - pw);
                        nPoly++;
                        polyWorst = std::max(polyWorst, pe / (1.0 + std::fabs(pw)));
                        if (pe > 1e-9 * (1.0 + std::fabs(pw))) {
                            polyWrong++;
                            polyWrongOff += std::fabs(pOff[s] - pw) > 1e-9 * (1.0 + std::fabs(pw));
                        }
                        // 2. which slots change
                        const double gw =
                            gfun(X[0] * scale, X[1] * scale, X[2] * scale, toLat);
                        const int padAxes = (i < PW || i >= L[0] - PW) +
                                            (j < PW || j >= L[1] - PW) +
                                            (k < PW || k >= L[2] - PW);
                        // hashed values: interpolated slots are off by O(1), copies by 0
                        const bool interp  = std::fabs(gOff[s] - gw) > 1e-8;
                        const bool exact   = gOff[s] == gw;
                        const bool chg     = gOn[s] != gOff[s];
                        const bool inScope = padAxes <= maxPadAxes;
                        if (interp && inScope) expected++;
                        if (chg) changed++;
                        if (chg && (exact || !inScope)) {
                            clobbered++;
                            show(1, "clobbered", b, bLev, i, j, k, padAxes, gOff[s], gOn[s], gw, 0);
                        }
                        if (!(interp && inScope)) continue;
                        // 3. centered oracle on the field (unzip buffer inside the padded box,
                        // element nodal values outside); default windows only
                        double want;
                        if (!oracle(b, I, X, hx, want)) {
                            if (!chg) unknown++;
                            continue;
                        }
                        compared++;
                        // the window can equal an element's node line (eOrder == DEG): no change
                        if (!chg && std::fabs(want - gOff[s]) > 1e-10) {
                            missed++;
                            show(0, "missed", b, bLev, i, j, k, padAxes, gOff[s], gOn[s], gw, want);
                        }
                        const double ve = std::fabs(gOn[s] - want);
                        valWorst = std::max(valWorst, ve);
                        if (ve > 1e-10) {
                            valueWrong++;
                            show(2, "value", b, bLev, i, j, k, padAxes, gOff[s], gOn[s], gw, want);
                        }
                    }
        }
        unsigned long loc[13] = {nPoly, polyWrong, expected, changed, missed,
                                 clobbered, compared, valueWrong,
                                 mesh->getCenteredFillFallbacks(), pathDiff, unknown,
                                 mesh->getCenteredFillShifted(), polyWrongOff};
        unsigned long glo[13];
        MPI_Allreduce(loc, glo, 13, MPI_UNSIGNED_LONG, MPI_SUM, acomm);
        double wl[2] = {polyWorst, valWorst}, wg[2];
        MPI_Allreduce(wl, wg, 2, MPI_DOUBLE, MPI_MAX, acomm);
        // polynomial exactness binds always; the centered oracle only when no window
        // was shifted (shifts happen where the ghost layer ends; they stay exact)
        // (one rank sees every element, so it must shift nothing)
        const bool exactOracle = glo[11] == 0;
        const bool ok = glo[1] == 0 && glo[3] > 0 && glo[5] == 0 && glo[6] > 0 &&
                        glo[9] == 0 && (mesh->getMPICommSize() > 1 || exactOracle) &&
                        (!exactOracle || (glo[7] == 0 && glo[4] <= glo[8]));
        if (!ok) bad++;
        if (!rank)
            std::printf(
                "eOrder=%u deg=%d: poly %lu wrong %lu (also wrong with fill off %lu, worst %.1e) | "
                "interpolated %lu changed %lu missed %lu fallbacks %lu "
                "clobbered %lu | compared %lu wrong %lu (worst %.1e) | "
                "dof2/batch diffs %lu unknown %lu shifted windows %lu %s\n",
                eOrder, DEG, glo[0], glo[1], glo[12], wg[0], glo[2], glo[3], glo[4],
                glo[8], glo[5], glo[6], glo[7], wg[1], glo[9], glo[10], glo[11],
                ok ? "ok" : "FAIL");
        delete[] ug;
        delete[] up;
        delete mesh;
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if (!rank)
        std::printf("\nunzip centered fill: %s\n", bad ? "FAIL" : "PASS");
    MPI_Finalize();
    return bad ? 1 : 0;
}
