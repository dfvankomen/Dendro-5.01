/**
 * @file unzipCenteredFill.cpp
 * @brief Plan for the centered 2:1 ghost fill (see unzipCenteredFill.h).
 */
#include "mesh.h"

#ifdef DENDRO_UNZIP_CENTERED_FILL

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <functional>
#include <cmath>
#include <map>

namespace ot {

namespace {
using Sweep = std::pair<uint32_t, uint16_t>;  // (box position, weight set)

// sort parallel arrays by key: streams the source side of a copy
void sortBy(std::vector<uint32_t>& val, std::vector<uint32_t>& key) {
    std::vector<std::pair<uint32_t, uint32_t>> t(val.size());
    for (size_t i = 0; i < val.size(); i++) t[i] = {key[i], val[i]};
    std::sort(t.begin(), t.end());
    for (size_t i = 0; i < val.size(); i++) key[i] = t[i].first, val[i] = t[i].second;
}

// re-index gathers, sweeps and targets into the gathers' bounding box (every
// sweep output lies between its inputs, so inside it)
void shrinkBox(CenteredFillBlockPlan& P, std::vector<Sweep>* sw) {
    const long bx = P.bx, by = P.by;
    long lo[3] = {LONG_MAX, LONG_MAX, LONG_MAX}, hi[3] = {-1, -1, -1};
    auto see = [&](long b) {
        const long q[3] = {b % bx, (b / bx) % by, b / (bx * by)};
        for (int a = 0; a < 3; a++) {
            lo[a] = std::min(lo[a], q[a]);
            hi[a] = std::max(hi[a], q[a]);
        }
    };
    for (auto b : P.gOutBox) see(b);
    for (auto b : P.gCgBox) see(b);
    for (auto b : P.gHBox) see(b);
    if (lo[0] == LONG_MAX) return;
    const long nx = hi[0] - lo[0] + 1, ny = hi[1] - lo[1] + 1, nz = hi[2] - lo[2] + 1;
    auto map = [&](long b) {
        const long q[3] = {b % bx - lo[0], (b / bx) % by - lo[1], b / (bx * by) - lo[2]};
        assert(q[0] >= 0 && q[0] < nx && q[1] >= 0 && q[1] < ny && q[2] >= 0 && q[2] < nz);
        return (uint32_t)(q[0] + nx * (q[1] + ny * q[2]));
    };
    for (auto& b : P.gOutBox) b = map(b);
    for (auto& b : P.gCgBox) b = map(b);
    for (auto& b : P.gHBox) b = map(b);
    for (auto& b : P.tBox) b = map(b);
    for (int h = 0; h < 3; h++)
        for (auto& e : sw[h]) e.first = map(e.first);
    P.bx = (unsigned int)nx;
    P.by = (unsigned int)ny;
    P.bz = (unsigned int)nz;
}

// sort each stage by position (a stage-h entry reads only gathers and stages
// < h) and compress into evenly spaced runs with one weight set
void buildRuns(CenteredFillBlockPlan& P, std::vector<Sweep>* sw) {
    for (int h = 0; h < 3; h++) {
        std::sort(sw[h].begin(), sw[h].end());
        for (size_t e = 0; e < sw[h].size();) {
            size_t f = e + 1;
            const uint32_t step = f < sw[h].size() ? sw[h][f].first - sw[h][e].first : 1;
            while (f < sw[h].size() && f - e < 65535 && sw[h][f].second == sw[h][e].second &&
                   sw[h][f].first - sw[h][f - 1].first == step)
                f++;
            P.runStart[h].push_back(sw[h][e].first);
            P.runStep[h].push_back(f - e > 1 ? step : 1);
            P.runLen[h].push_back((uint16_t)(f - e));
            P.runW[h].push_back(sw[h][e].second);
            e = f;
        }
    }
}

// hanging values of one element as sparse weights over zipped indices: probe
// the element's boundary nodes with unit vectors once, keep nodes that differ
// from a direct read
struct HangWeights {
    std::vector<double> probeVals;
    std::map<unsigned int, std::vector<std::pair<uint32_t, double>>> w;  // node -> terms
};

// weights of a hanging pattern in local boundary-node terms, shared across
// elements and remeshes: the interpolation depends only on which faces/edges
// hang and their child numbers
struct HangPattern {
    std::vector<unsigned int> hn;                                          // hanging nodes
    std::map<unsigned int, std::vector<std::pair<unsigned int, double>>> w;  // node -> (local node, weight)
};
typedef std::array<uint8_t, 19> HangKey;  // [0] element order, then 18 faces/edges: hang ? cnum + 1 : 0
// NOTE: unguarded; plan builds run serially, and interpolation depends only on element order
std::map<HangKey, HangPattern>& hangCache() {
    static std::map<HangKey, HangPattern> c;
    return c;
}
}  // namespace

void Mesh::buildCenteredFillPlan() {
    const double tBuild0 = MPI_Wtime();
    for (double& t : m_uiCFBuildT) t = 0.0;
    m_uiCFPlan.clear();
    m_uiCFFallback = 0;
    m_uiCFShifted  = 0;
    constexpr unsigned int d = DENDRO_UNZIP_CENTERED_DEGREE;
    static_assert(d >= 2 && d % 2 == 0, "centered fill degree must be even");
    m_uiCFWeights.build(d);
    m_uiCFPlanBuilt = true;
    if (!m_uiIsActive) return;

    const int p = (int)m_uiElementOrder;
    if (p % 2) {  // odd order: coarse lattice parity differs per element; keep element unzip
        dendro::logger::warn(dendro::logger::Scope{"MESH"},
                             "centered fill skipped: odd element order");
        return;
    }
#ifdef DENDRO_UNZIP_CENTERED_EDGES
    constexpr int maxPadAxes = 3;
#else
    constexpr int maxPadAxes = 1;
#endif
    const int R          = (int)d + 1;  // window reach past the target
    const long long dmax = 1LL << m_uiMaxDepth;
    const ot::TreeNode* pNodes = m_uiAllElements.data();
    const int np1              = p + 1;

    // random zipped vector: a direct read equals the element value only off hanging nodes
    std::vector<double> probe(this->getDegOfFreedom());
    for (std::size_t i = 0; i < probe.size(); i++) {
        uint64_t h = (i + 1) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 31;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
        probe[i] = (double)(h >> 11) / (double)(1ull << 53) + 0.5;
    }
    std::vector<double> unitv(probe.size(), 0.0);
    std::map<unsigned int, HangWeights> hang;  // per element, shared across blocks
    const int eo1 = p + 1;
    // interpolated probe per element: cheap test for whether a node hangs
    std::map<unsigned int, std::vector<double>> probed;
    auto probeOf = [&](unsigned int ele) -> const std::vector<double>& {
        auto f = probed.find(ele);
        if (f != probed.end()) return f->second;
        const double tP0 = MPI_Wtime();
        std::vector<double>& v = probed[ele];
        v.resize(m_uiNpE);
        this->getElementNodalValues(probe.data(), v.data(), ele);
        m_uiCFBuildT[5] += MPI_Wtime() - tP0;
        return v;
    };
    // full weights only for elements with a hanging node that is actually read
    auto hangOf = [&](unsigned int ele, const unsigned int* cg_e) -> HangWeights& {
        auto f = hang.find(ele);
        if (f != hang.end()) return f->second;
        HangWeights& H = hang[ele];
        H.probeVals = probeOf(ele);
        const double tH0 = MPI_Wtime();
        std::vector<unsigned int> hn;  // hanging nodes
        for (unsigned int n = 0; n < m_uiNpE; n++)
            if (H.probeVals[n] != probe[cg_e[n]]) hn.push_back(n);
        if (hn.empty()) {
            m_uiCFBuildT[5] += MPI_Wtime() - tH0;
            return H;
        }
        // the weights must reproduce the probe; sums of <= (p+1)^2 O(1) terms,
        // so 1e-10 is a loose roundoff bound
        auto reproduces = [&]() {
            for (unsigned int n : hn) {
                auto it = H.w.find(n);
                if (it == H.w.end()) return false;
                double chk = 0.0;
                for (auto& t : it->second) chk += t.second * probe[t.first];
                if (std::fabs(chk - H.probeVals[n]) > 1e-10) return false;
            }
            return true;
        };
        HangKey key;
        key[0] = (uint8_t)p;
        for (unsigned int i = 0; i < 18; i++) {
            unsigned int cn = 0;
            const bool hg = i < 6 ? this->isFaceHanging(ele, i, cn)
                                  : this->isEdgeHanging(ele, i, cn);
            key[1 + i] = hg ? (uint8_t)(cn + 1) : 0;
        }
        auto& cache = hangCache();
        auto ci     = cache.find(key);
        if (ci != cache.end() && ci->second.hn == hn) {
            bool dup = false;  // two local nodes on one zipped index: rebuild
            for (unsigned int n : hn) {
                auto& tl = H.w[n];
                for (auto& t : ci->second.w[n]) tl.push_back({cg_e[t.first], t.second});
                std::sort(tl.begin(), tl.end());  // sample order: ascending zipped index
                for (size_t k = 1; k < tl.size(); k++) dup |= tl[k].first == tl[k - 1].first;
            }
            if (!dup && reproduces()) {
                m_uiCFBuildT[5] += MPI_Wtime() - tH0;
                return H;
            }
            H.w.clear();
        }
        std::vector<std::pair<unsigned int, unsigned int>> cl;  // (zipped, local) boundary nodes
        for (int k = 0; k < eo1; k++)
            for (int j = 0; j < eo1; j++)
                for (int i = 0; i < eo1; i++)
                    if (i == 0 || i == p || j == 0 || j == p || k == 0 || k == p) {
                        const unsigned int m = i + eo1 * (j + eo1 * k);
                        cl.push_back({cg_e[m], m});
                    }
        std::sort(cl.begin(), cl.end());
        cl.erase(std::unique(cl.begin(), cl.end(),
                             [](const std::pair<unsigned int, unsigned int>& x,
                                const std::pair<unsigned int, unsigned int>& y) {
                                 return x.first == y.first;
                             }),
                 cl.end());  // keeps the lowest local node per zipped index
        std::vector<double> v(m_uiNpE);
        for (auto& cm : cl) {
            unitv[cm.first] = 1.0;
            this->getElementNodalValues(unitv.data(), v.data(), ele);
            unitv[cm.first] = 0.0;
            for (unsigned int n : hn)
                if (v[n] != 0.0) H.w[n].push_back({cm.first, v[n]});
        }
        if (!reproduces()) {
            dendro::logger::error(dendro::logger::Scope{"MESH"},
                                  "centered fill: hanging weights incomplete");
            MPI_Abort(m_uiCommGlobal, 1);
        }
        HangPattern& hp = cache[key];
        hp.hn           = hn;
        hp.w.clear();
        for (unsigned int n : hn)
            for (auto& t : H.w[n]) {
                auto lm = std::lower_bound(cl.begin(), cl.end(), std::make_pair(t.first, 0u));
                hp.w[n].push_back({lm->second, t.second});
            }
        m_uiCFBuildT[5] += MPI_Wtime() - tH0;
        return H;
    };
    std::vector<unsigned int> eid;
    std::vector<int8_t> memo;      // 0 unvisited, 1 ok, -1 no window
    std::vector<uint16_t> wsel;    // chosen weight set
    std::vector<uint8_t> emitted;
    std::vector<int32_t> srcEle;   // lattice source: -1 none, -2 unzip buffer, else coarse slot

    double tp = MPI_Wtime();
    auto lap = [&](int slot) {
        const double t = MPI_Wtime();
        m_uiCFBuildT[slot] += t - tp;
        tp = t;
    };
    for (unsigned int blk = 0; blk < m_uiLocalBlockList.size(); blk++) {
        const ot::Block& B = m_uiLocalBlockList[blk];
        const unsigned int bLev =
            pNodes[B.getLocalElementBegin()].getLevel();
        const long long esz = 1LL << (m_uiMaxDepth - bLev);
        const int PW        = (int)B.get1DPadWidth();
        const int L[3]      = {(int)B.getAllocationSzX(),
                               (int)B.getAllocationSzY(),
                               (int)B.getAllocationSzZ()};
        const ot::TreeNode bn = B.getBlockNode();
        const long long bmin[3] = {bn.minX(), bn.minY(), bn.minZ()};

        // sources: the elements unzip itself reads for this block (their nodal
        // values are valid on this rank), coarser and same level, lattice values only
        this->blkUnzipElementIDs(blk, eid);
        for (unsigned int e = B.getLocalElementBegin(); e < B.getLocalElementEnd(); e++)
            eid.push_back(e);
        std::vector<unsigned int> coarse, same;
        for (unsigned int e : eid) {
            if (pNodes[e].getLevel() < bLev) coarse.push_back(e);
            else if (pNodes[e].getLevel() == bLev) same.push_back(e);
        }
        std::sort(coarse.begin(), coarse.end());
        coarse.erase(std::unique(coarse.begin(), coarse.end()), coarse.end());
        std::sort(same.begin(), same.end());
        same.erase(std::unique(same.begin(), same.end()), same.end());
        if (coarse.empty()) continue;
        unsigned long shifted = 0;

        // positions in block fine-node units, origin at the block's first node
        auto fpos = [&](long long X, int dim) {
            const long long t = (X - bmin[dim]) * p;
            assert(t % esz == 0);
            return (int)(t / esz);
        };
        std::vector<std::array<int, 3>> c0(coarse.size());
        for (size_t c = 0; c < coarse.size(); c++) {
            assert(pNodes[coarse[c]].getLevel() + 1 == bLev);
            c0[c] = {fpos(pNodes[coarse[c]].minX(), 0),
                     fpos(pNodes[coarse[c]].minY(), 1),
                     fpos(pNodes[coarse[c]].minZ(), 2)};
        }
        std::vector<std::array<int, 3>> s0pos(same.size());
        for (size_t c = 0; c < same.size(); c++)
            s0pos[c] = {fpos(pNodes[same[c]].minX(), 0), fpos(pNodes[same[c]].minY(), 1),
                        fpos(pNodes[same[c]].minZ(), 2)};
        int dlo[3], dhi[3], blo[3], bdim[3];
        for (int a = 0; a < 3; a++) {
            dlo[a]  = fpos(0, a);
            dhi[a]  = fpos(dmax, a);
            blo[a]  = -PW - R;
            blo[a] -= (blo[a] % 2 != 0);  // even, so lattice parity is q % 2
            bdim[a] = (L[a] - 1 - PW + R) - blo[a] + 1;
        }
        const std::size_t vol = (std::size_t)bdim[0] * bdim[1] * bdim[2];
        memo.assign(vol, 0);
        wsel.assign(vol, 0);
        emitted.assign(vol, 0);
        srcEle.assign(vol, -1);
        auto bidx = [&](const int* q) {
            return (std::size_t)(q[0] - blo[0]) +
                   (std::size_t)bdim[0] *
                       ((q[1] - blo[1]) + (std::size_t)bdim[1] * (q[2] - blo[2]));
        };
        auto inBox = [&](const int* q) {
            for (int a = 0; a < 3; a++)
                if (q[a] < blo[a] || q[a] >= blo[a] + bdim[a]) return false;
            return true;
        };
        auto inDomain = [&](const int* q) {
            for (int a = 0; a < 3; a++)
                if (q[a] < dlo[a] || q[a] > dhi[a]) return false;
            return true;
        };
        auto inPadded = [&](const int* q) {
            for (int a = 0; a < 3; a++)
                if (q[a] < -PW || q[a] > L[a] - 1 - PW) return false;
            return true;
        };
        auto coarseOf = [&](const int* q) {  // coarse element whose closure holds q
            for (size_t c = 0; c < coarse.size(); c++) {
                bool in = true;
                for (int a = 0; a < 3 && in; a++)
                    in = q[a] >= c0[c][a] && q[a] <= c0[c][a] + 2 * p;
                if (in) return (int)c;
            }
            return -1;
        };

        lap(1);
        // sources for coarse-lattice points (all coordinates even)
        for (int z = blo[2]; z < blo[2] + bdim[2]; z += 2)
            for (int y = blo[1]; y < blo[1] + bdim[1]; y += 2)
                for (int x = blo[0]; x < blo[0] + bdim[0]; x += 2) {
                    const int q[3] = {x, y, z};
                    if (!inDomain(q)) continue;
                    if (inPadded(q)) {
                        srcEle[bidx(q)] = -2;
                        continue;
                    }
                    const int c = coarseOf(q);
                    if (c >= 0) {
                        const int node = ((x - c0[c][0]) / 2) +
                                         np1 * (((y - c0[c][1]) / 2) +
                                                np1 * ((z - c0[c][2]) / 2));
                        srcEle[bidx(q)] = c * (int)m_uiNpE + node;
                        continue;
                    }
                    for (size_t c2 = 0; c2 < same.size(); c2++) {
                        bool in = true;
                        for (int a = 0; a < 3 && in; a++)
                            in = q[a] >= s0pos[c2][a] && q[a] <= s0pos[c2][a] + p;
                        if (!in) continue;
                        const int node = (x - s0pos[c2][0]) +
                                         np1 * ((y - s0pos[c2][1]) + np1 * (z - s0pos[c2][2]));
                        srcEle[bidx(q)] = (int)(coarse.size() + c2) * (int)m_uiNpE + node;
                        break;
                    }
                }

        lap(2);
        const double ctr[3] = {(L[0] - 1 - 2 * PW) / 2.0,
                               (L[1] - 1 - 2 * PW) / 2.0,
                               (L[2] - 1 - 2 * PW) / 2.0};

        // a value at q is computable if, along its highest odd axis, some
        // window of d+1 lattice-spaced inputs (centered first) is computable
        std::function<bool(const int*)> solve = [&](const int* q) -> bool {
            const std::size_t bi = bidx(q);
            if (memo[bi]) return memo[bi] > 0;
            int h = -1;
            for (int a = 2; a >= 0 && h < 0; a--)
                if (q[a] & 1) h = a;
            bool ok = false;
            if (h < 0) {
                ok = srcEle[bi] != -1;
            } else {
                const int tw  = ctr[h] > q[h] ? 1 : -1;  // exact-center tie goes low
                const int sc  = tw > 0 ? -((int)d - 1) : -((int)d + 1);
                for (int k = 0; k <= 2 * (int)d && !ok; k++) {
                    // shifts 0, toward block, away, 2x toward, ...
                    const int step = (k + 1) / 2 * ((k & 1) ? tw : -tw);
                    const int s0   = sc + 2 * step;
                    if (s0 < -(2 * (int)d - 1) || s0 > -1) continue;
                    ok = true;
                    for (int j = 0; j <= (int)d && ok; j++) {
                        int r[3] = {q[0], q[1], q[2]};
                        r[h] += s0 + 2 * j;
                        ok = inBox(r) && solve(r);
                    }
                    if (ok) {
                        wsel[bi] = (uint16_t)CenteredFillWeights::id_of(s0, d);
                        shifted += s0 != sc;
                    }
                }
            }
            memo[bi] = ok ? 1 : -1;
            return ok;
        };

        CenteredFillBlockPlan P;
        P.blk = blk;
        P.bx = bdim[0];
        P.by = bdim[1];
        P.bz = bdim[2];
        std::vector<unsigned int> srcList = coarse;
        srcList.insert(srcList.end(), same.begin(), same.end());

        std::vector<uint32_t> eleBox, eleSlot;  // element-sourced lattice inputs
        std::vector<Sweep> sw[3];  // sweep entries per direction
        std::function<void(const int*)> emit = [&](const int* q) {
            const std::size_t bi = bidx(q);
            if (emitted[bi]) return;
            emitted[bi] = 1;
            int h = -1;
            for (int a = 2; a >= 0 && h < 0; a--)
                if (q[a] & 1) h = a;
            if (h < 0) {
                if (srcEle[bi] == -2) {
                    P.gOutBox.push_back((uint32_t)bi);
                    P.gOutIdx.push_back((uint32_t)((q[0] + PW) +
                                                   L[0] * ((q[1] + PW) +
                                                           L[1] * (q[2] + PW))));
                } else {
                    eleBox.push_back((uint32_t)bi);
                    eleSlot.push_back((uint32_t)srcEle[bi]);
                }
                return;
            }
            const int s0 = m_uiCFWeights.s0[wsel[bi]];
            for (int j = 0; j <= (int)d; j++) {
                int r[3] = {q[0], q[1], q[2]};
                r[h] += s0 + 2 * j;
                emit(r);
            }
            sw[h].push_back({(uint32_t)bi, wsel[bi]});
        };

        for (int k = 0; k < L[2]; k++)
            for (int j = 0; j < L[1]; j++)
                for (int i = 0; i < L[0]; i++) {
                    const int q[3] = {i - PW, j - PW, k - PW};
                    if (!((q[0] | q[1] | q[2]) & 1)) continue;  // on the lattice
                    const int padAxes =
                        (i < PW || i >= L[0] - PW) + (j < PW || j >= L[1] - PW) +
                        (k < PW || k >= L[2] - PW);
                    if (padAxes > maxPadAxes || !inDomain(q)) continue;
                    if (coarseOf(q) < 0) continue;  // not interpolated from a coarser element
                    if (!solve(q)) {
                        m_uiCFFallback++;
                        continue;
                    }
                    emit(q);
                    P.tBox.push_back((uint32_t)bidx(q));
                    P.tIdx.push_back((uint32_t)(i + L[0] * (j + L[1] * k)));
                }
        m_uiCFShifted += shifted;
        lap(3);
        // direct zipped reads where the probe shows no hanging interpolation, else
        // the element's cached hanging weights
        P.gHOff.push_back(0);
        for (size_t g = 0; g < eleBox.size(); g++) {
            const unsigned int ele  = srcList[eleSlot[g] / m_uiNpE];
            const unsigned int node = eleSlot[g] % m_uiNpE;
            const unsigned int* cg_e = &m_uiE2NMapping_CG[(std::size_t)ele * m_uiNpE];
            if (probeOf(ele)[node] == probe[cg_e[node]]) {  // not hanging: direct read
                P.gCgBox.push_back(eleBox[g]);
                P.gCgIdx.push_back(cg_e[node]);
                continue;
            }
            HangWeights& H = hangOf(ele, cg_e);
            auto it = H.w.find(node);
            if (it == H.w.end()) {
                P.gCgBox.push_back(eleBox[g]);
                P.gCgIdx.push_back(cg_e[node]);
                continue;
            }
            for (auto& t : it->second) {
                P.gHIdx.push_back(t.first);
                P.gHW.push_back(t.second);
            }
            P.gHBox.push_back(eleBox[g]);
            P.gHOff.push_back((uint32_t)P.gHIdx.size());
        }
        lap(4);
        shrinkBox(P, sw);
        buildRuns(P, sw);
        lap(6);
        sortBy(P.gOutBox, P.gOutIdx);
        sortBy(P.gCgBox, P.gCgIdx);
        sortBy(P.tBox, P.tIdx);
        lap(7);
        if (!P.tBox.empty()) m_uiCFPlan.push_back(std::move(P));
    }
    m_uiCFBuildT[0] = MPI_Wtime() - tBuild0;
}

}  // namespace ot

#endif
