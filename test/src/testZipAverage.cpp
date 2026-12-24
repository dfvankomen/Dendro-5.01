// Mesh::zipAverage on a z-mirrored octree with 2:1 jumps against a brute-force
// mean over the global element list, z -> 1 - z parity of C6 derivatives (zip
// alone must break it), E6 zip values, and the one-rank result. Catches a copy
// missed, counted twice, taken from another level or lost between ranks.
// Usage: mpirun -np <n> testZipAverage [grain, large = inactive ranks]

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "TreeNode.h"
#include "dendro.h"
#include "derivatives.h"
#include "mesh.h"
#include "meshUtils.h"

static const unsigned int P = 6;
static unsigned int grain   = 10;  // elements per active rank, at least
using Key = std::array<long, 3>;   // node position in units of h_finest / P

// level 2, one level finer in a z-symmetric, x- and y-lopsided region, and one
// more in part of that
static std::vector<ot::TreeNode> mirroredLeaves(MPI_Comm comm) {
    std::vector<ot::TreeNode> leaves;
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank) return leaves;
    const unsigned int h = 1u << (m_uiMaxDepth - 2);
    for (unsigned int k = 0; k < 4; k++)
        for (unsigned int j = 0; j < 4; j++)
            for (unsigned int i = 0; i < 4; i++) {
                ot::TreeNode t(i * h, j * h, k * h, 2, m_uiDim, m_uiMaxDepth);
                if (i > 2 || j > 1) {
                    leaves.push_back(t);
                    continue;
                }
                std::vector<ot::TreeNode> kids;
                t.addChildren(kids);
                const bool middle = i == 1 && j == 0 && (k == 1 || k == 2);
                for (const ot::TreeNode& c : kids)
                    if (middle)
                        const_cast<ot::TreeNode&>(c).addChildren(leaves);
                    else
                        leaves.push_back(c);
            }
    return leaves;
}

static ot::Mesh* makeMesh(MPI_Comm comm, const char* blockSpan) {
    setenv("DENDRO_OCT2BLK_MAX_SPAN", blockSpan, 1);
    std::vector<ot::TreeNode> leaves = mirroredLeaves(comm);
    ot::Mesh* m =
        ot::createMesh(leaves.data(), leaves.size(), P, comm, 0,
                       ot::SM_TYPE::FDM, grain, 0.1, DENDRO_DEFAULT_SF_K);
    m->setDomainBounds(Point(0, 0, 0), Point(1, 1, 1));
    return m;
}

static Key nodeKey(const ot::Mesh* m, unsigned int cg) {
    const unsigned int dg  = m->getCG2DGMap()[cg],
                       npE = m->getNumNodesPerElement();
    const ot::TreeNode& t  = m->getAllElements()[dg / npE];
    const long h           = 1L << (m_uiMaxDepth - t.getLevel());
    const long n           = dg % npE;
    return {(long)t.getX() * P + (n % (P + 1)) * h,
            (long)t.getY() * P + (n / (P + 1) % (P + 1)) * h,
            (long)t.getZ() * P + (n / ((P + 1) * (P + 1))) * h};
}

// owned node values of every rank, on every rank
static std::map<Key, double> gatherNodes(const ot::Mesh* m, const double* v,
                                         MPI_Comm comm) {
    std::vector<long> keys;
    std::vector<double> vals;
    if (m->isActive())
        for (unsigned int c = m->getNodeLocalBegin(); c < m->getNodeLocalEnd();
             c++) {
            const Key k = nodeKey(m, c);
            keys.insert(keys.end(), k.begin(), k.end());
            vals.push_back(v[c]);
        }
    int np, n = vals.size();
    MPI_Comm_size(comm, &np);
    std::vector<int> cnt(np), off(np, 0), cnt3(np), off3(np, 0);
    MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
    for (int p = 0; p < np; p++) {
        if (p) off[p] = off[p - 1] + cnt[p - 1];
        cnt3[p] = 3 * cnt[p];
        off3[p] = 3 * off[p];
    }
    const int tot = off[np - 1] + cnt[np - 1];
    std::vector<long> allK(3 * (size_t)tot);
    std::vector<double> allV(tot);
    MPI_Allgatherv(keys.data(), 3 * n, MPI_LONG, allK.data(), cnt3.data(),
                   off3.data(), MPI_LONG, comm);
    MPI_Allgatherv(vals.data(), n, MPI_DOUBLE, allV.data(), cnt.data(),
                   off.data(), MPI_DOUBLE, comm);
    std::map<Key, double> out;
    for (int q = 0; q < tot; q++)
        out[{allK[3 * q], allK[3 * q + 1], allK[3 * q + 2]}] = allV[q];
    return out;
}

// |a - b|, infinite if either is not finite: std::max would drop a NaN
static double gap(double a, double b) {
    const double d = std::fabs(a - b);
    return std::isfinite(d) ? d : HUGE_VAL;
}

static double maxDiff(const std::map<Key, double>& a,
                      const std::map<Key, double>& b) {
    if (a.size() != b.size()) return HUGE_VAL;
    double d = 0;
    for (const auto& [k, v] : a) {
        const auto it = b.find(k);
        d = std::max(d, it == b.end() ? HUGE_VAL : gap(v, it->second));
    }
    return d;
}

// largest |v(x, y, z) - parity * v(x, y, 1 - z)|
static double mirrorBreak(const std::map<Key, double>& a, double parity) {
    const long top = (1L << m_uiMaxDepth) * P;
    double d       = 0;
    for (const auto& [k, v] : a) {
        const auto it = a.find({k[0], k[1], top - k[2]});
        d = std::max(d, it == a.end() ? HUGE_VAL : gap(v, parity * it->second));
    }
    return d;
}

// a value in [0, 1) set by the point and the block that computes it
static double blockValue(const Key& at, const Key& blk, long blkLev) {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (long w : {at[0], at[1], at[2], blk[0], blk[1], blk[2], blkLev}) {
        s ^= (uint64_t)w + 0x9E3779B97F4A7C15ull + (s << 6) + (s >> 2);
        s *= 0xBF58476D1CE4E5B9ull;
        s ^= s >> 31;
    }
    return (double)(s >> 11) / 9007199254740992.0;
}

struct Elem {
    long x, y, z, lev, bx, by, bz, blev, rank;
};

// error of zipAverage against the mean over the coarsest elements that touch
// each node; *crossRank counts nodes whose copies sit on several ranks
static double meanError(MPI_Comm comm, const char* span, long* crossRank) {
    ot::Mesh* m = makeMesh(comm, span);
    int np, rank;
    MPI_Comm_size(comm, &np);
    MPI_Comm_rank(comm, &rank);
    const unsigned int dof = 2;
    std::vector<Elem> mine;
    std::vector<double> z;
    if (m->isActive()) {
        const size_t unSz = m->getDegOfFreedomUnZip();
        std::vector<double> uz(unSz * dof, NAN);
        z.assign((size_t)m->getDegOfFreedom() * dof, NAN);
        for (const ot::Block& b : m->getLocalBlockList()) {
            const ot::TreeNode t = b.getBlockNode();
            const long h         = 1L << (m_uiMaxDepth - b.getRegularGridLev());
            const long pw        = b.get1DPadWidth();
            const long s[3]      = {(long)b.getAllocationSzX(),
                                    (long)b.getAllocationSzY(),
                                    (long)b.getAllocationSzZ()};
            const Key bk = {(long)t.getX(), (long)t.getY(), (long)t.getZ()};
            for (long k = pw; k < s[2] - pw; k++)
                for (long j = pw; j < s[1] - pw; j++)
                    for (long i = pw; i < s[0] - pw; i++) {
                        const Key at = {bk[0] * P + (i - pw) * h,
                                        bk[1] * P + (j - pw) * h,
                                        bk[2] * P + (k - pw) * h};
                        const size_t q =
                            b.getOffset() + i + s[0] * (j + s[1] * k);
                        uz[q]        = blockValue(at, bk, t.getLevel());
                        uz[unSz + q] = -3.0 * uz[q];
                    }
            for (unsigned int e = b.getLocalElementBegin();
                 e < b.getLocalElementEnd(); e++) {
                const ot::TreeNode& a = m->getAllElements()[e];
                mine.push_back({(long)a.getX(), (long)a.getY(), (long)a.getZ(),
                                (long)a.getLevel(), bk[0], bk[1], bk[2],
                                (long)t.getLevel(), rank});
            }
        }
        m->zipAverage(uz.data(), z.data(), dof);
    }
    int n = mine.size() * 9;
    std::vector<int> cnt(np), off(np, 0);
    MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
    for (int p = 1; p < np; p++) off[p] = off[p - 1] + cnt[p - 1];
    std::vector<Elem> all((off[np - 1] + cnt[np - 1]) / 9);
    MPI_Allgatherv(mine.data(), n, MPI_LONG, all.data(), cnt.data(), off.data(),
                   MPI_LONG, comm);

    double err  = 0;
    long nCross = 0;
    if (m->isActive())
        for (unsigned int c = m->getNodeLocalBegin(); c < m->getNodeLocalEnd();
             c++) {
            const Key at = nodeKey(m, c);
            long lev     = m_uiMaxDepth + 1;
            int count    = 0;
            double sum   = 0;
            bool cross   = false;
            for (const Elem& e : all) {
                const long h = (1L << (m_uiMaxDepth - e.lev)) * P;
                if (at[0] < e.x * P || at[0] > e.x * P + h || at[1] < e.y * P ||
                    at[1] > e.y * P + h || at[2] < e.z * P ||
                    at[2] > e.z * P + h || e.lev > lev)
                    continue;
                if (e.lev < lev) {
                    lev   = e.lev;
                    count = 0;
                    sum   = 0;
                    cross = false;
                }
                count++;
                sum += blockValue(at, {e.bx, e.by, e.bz}, e.blev);
                cross |= e.rank != rank;
            }
            nCross += cross;
            const double want = sum / count;
            err               = std::max(err, gap(z[c], want));
            err = std::max(err, gap(z[m->getDegOfFreedom() + c], -3 * want));
        }
    MPI_Allreduce(&nCross, crossRank, 1, MPI_LONG, MPI_SUM, comm);
    double worst;
    MPI_Allreduce(&err, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
    delete m;
    return worst;
}

// d/d(axis) of a function even in z about 1/2, zipped either way
static std::map<Key, double> zippedDeriv(MPI_Comm comm, const char* span,
                                         const std::string& scheme, int axis,
                                         bool average) {
    ot::Mesh* m = makeMesh(comm, span);
    std::vector<double> z;
    if (m->isActive()) {
        std::function<void(double, double, double, double*)> f =
            [](double x, double y, double z, double* v) {
                const double w = z - 0.5;
                v[0] = std::sin(7 * x + 1) * std::cos(5 * y) * std::cos(9 * w) *
                       std::exp(x * w * w);
            };
        double* u  = m->createCGVector<double>(f, 1);
        // zeroed like the solver's vectors: unzip leaves the padding outside
        // the domain alone, and compact operators multiply it by zero
        double* uz = m->createUnZippedVector<double>(0.0, 1);
        m->readFromGhostBegin(u, 1);
        m->readFromGhostEnd(u, 1);
        m->unzip(u, uz, 1);
        std::vector<double> d(m->getDegOfFreedomUnZip(), 0.0);
        dendroderivs::DendroDerivatives dd(scheme, "E6", P);
        for (const ot::Block& b : m->getLocalBlockList()) {
            const unsigned int sz[3] = {b.getAllocationSzX(),
                                        b.getAllocationSzY(),
                                        b.getAllocationSzZ()};
            dd.set_maximum_block_size((size_t)sz[0] * sz[1] * sz[2]);
            const double hx = 1.0 / ((double)(1u << b.getRegularGridLev()) * P);
            double* out     = d.data() + b.getOffset();
            const double* in      = uz + b.getOffset();
            const unsigned int bf = b.getBlkNodeFlag();
            if (axis == 0) dd.grad_x(out, in, hx, sz, bf);
            if (axis == 2) dd.grad_z(out, in, hx, sz, bf);
        }
        z.resize(m->getDegOfFreedom());
        if (average)
            m->zipAverage(d.data(), z.data());
        else
            m->zip(d.data(), z.data());
        delete[] u;
        delete[] uz;
    }
    const std::map<Key, double> out = gatherNodes(m, z.data(), comm);
    delete m;
    return out;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, np;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &np);
    m_uiMaxDepth = 6;
    if (argc > 1) grain = std::atoi(argv[1]);
    _InitializeHcurve(m_uiDim);

    ot::Mesh* probe = makeMesh(comm, "2");
    int act = probe->isActive(), nAct = 0;
    MPI_Allreduce(&act, &nAct, 1, MPI_INT, MPI_SUM, comm);
    delete probe;
    if (!rank) std::printf("active ranks: %d of %d\n", nAct, np);

    bool ok    = true;
    auto check = [&](const char* what, double got, bool below, double limit) {
        const bool pass =
            std::isfinite(got) && (below ? got <= limit : got >= limit);
        ok &= pass;
        if (!rank)
            std::printf("  %-34s %.2e (%s %.0e): %s\n", what, got,
                        below ? "at most" : "at least", limit,
                        pass ? "ok" : "FAIL");
    };
    // absolute limits; values are of order 1 (mean) and 10 (derivatives, with
    // 1 / h amplifying round-off by up to 200)
    const double roundOff = 1e-11;

    for (const char* span : {"0", "2"}) {
        if (!rank) std::printf("block span %s\n", span);
        long cross = 0;
        check("mean error", meanError(comm, span, &cross), true, 1e-14);
        check("nodes shared between ranks", cross, false, np > 1 ? 100 : 0);
        // a partition cuts larger blocks without regard to the mirror plane
        if (np > 1 && span[0] != '0') continue;
        for (int axis : {0, 2}) {
            const double parity = axis == 2 ? -1 : 1;
            const auto cz       = zippedDeriv(comm, span, "C6_1", axis, false);
            const auto ca       = zippedDeriv(comm, span, "C6_1", axis, true);
            const auto ez       = zippedDeriv(comm, span, "E6", axis, false);
            const auto ea       = zippedDeriv(comm, span, "E6", axis, true);
            check("C6 mirror break, zip", mirrorBreak(cz, parity), false, 1e-8);
            check("C6 mirror break, zipAverage", mirrorBreak(ca, parity), true,
                  roundOff);
            check("E6 mirror break, zip", mirrorBreak(ez, parity), true,
                  roundOff);
            check("E6 zipAverage - zip", maxDiff(ea, ez), true, roundOff);
            if (np > 1 && span[0] == '0') {
                // every rank builds the one-rank mesh on its own
                const auto one =
                    zippedDeriv(MPI_COMM_SELF, span, "C6_1", axis, true);
                check("C6 np ranks - one rank", maxDiff(ca, one), true,
                      roundOff);
            }
        }
    }
    if (!rank)
        std::printf("testZipAverage np %d: %s\n", np, ok ? "PASS" : "FAIL");
    MPI_Finalize();
    return ok ? 0 : 1;
}
