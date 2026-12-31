// Oracle: on an octree symmetric under z -> -z, cut into ranks along the curve
// at random places, the mirror rule's blocks (all ranks together) map onto
// themselves under the mirror and cover each local octant once; the default
// rule must fail the mirror check for some cut (fixture check). An octree that
// is not symmetric must still get valid blocks. Catches blocks that differ
// across z = 0 (different compact line lengths at mirror points).
#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#include "TreeNode.h"
#include "block.h"
#include "dendro.h"
#include "octUtils.h"

namespace {

using BlockKey = std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned>;

const unsigned int maxDepth = 8;
const unsigned int eleOrder = 6;

unsigned int side(unsigned int level) { return 1u << (maxDepth - level); }

// refines octants that touch a small ball on the plane z = 0 (z = D/2 here),
// twice, then one extra octant above the plane when asymmetric
std::vector<ot::TreeNode> buildTree(bool asymmetric) {
    std::vector<ot::TreeNode> tree, children;
    createRegularOctree(tree, 3, m_uiDim, maxDepth, MPI_COMM_SELF);
    const double c[3] = {0.3 * side(0), 0.55 * side(0), 0.5 * side(0)};
    for (unsigned int pass = 0; pass < 2; pass++) {
        const double r = (pass == 0 ? 0.2 : 0.09) * side(0);
        std::vector<ot::TreeNode> next;
        for (const ot::TreeNode& o : tree) {
            double d2                = 0.0;
            const unsigned int lo[3] = {o.minX(), o.minY(), o.minZ()};
            const unsigned int hi[3] = {o.maxX(), o.maxY(), o.maxZ()};
            for (int k = 0; k < 3; k++) {
                const double q = std::clamp(c[k], (double)lo[k], (double)hi[k]);
                d2 += (q - c[k]) * (q - c[k]);
            }
            if (d2 <= r * r) {
                o.getChildrenInMortonOrdering(children);
                next.insert(next.end(), children.begin(), children.end());
            } else {
                next.push_back(o);
            }
        }
        tree.swap(next);
    }
    if (asymmetric) {
        for (size_t i = 0; i < tree.size(); i++) {
            if (tree[i].getLevel() == 3 && tree[i].minZ() >= side(1)) {
                const ot::TreeNode o = tree[i];
                tree.erase(tree.begin() + i);
                o.getChildrenInMortonOrdering(children);
                tree.insert(tree.end(), children.begin(), children.end());
                break;
            }
        }
    }
    std::sort(tree.begin(), tree.end());
    return tree;
}

BlockKey mirrorKey(const BlockKey& b) {
    auto [x, y, z, lev, reg] = b;
    return {x, y, side(0) - z - side(lev), lev, reg};
}

// blocks of every rank for the cut [cuts[r], cuts[r+1]); false if a rank's
// blocks do not cover its octants exactly once at their regular level
bool decompose(const std::vector<ot::TreeNode>& tree,
               const std::vector<size_t>& cuts, bool mirror,
               std::set<BlockKey>& blocks) {
    std::vector<ot::TreeNode> splitters;
    for (size_t r = 0; r + 1 < cuts.size(); r++) {
        splitters.push_back(tree[cuts[r]]);
        splitters.push_back(tree[cuts[r + 1] - 1]);
    }
    bool valid = true;
    for (size_t r = 0; r + 1 < cuts.size(); r++) {
        std::vector<ot::TreeNode> nodes = tree;
        std::vector<ot::Block> list;
        unsigned int dmin, dmax;
        octree2BlockDecomposition(nodes, list, maxDepth, dmin, dmax, cuts[r],
                                  cuts[r + 1], eleOrder, 0, NULL, 0,
                                  mirror ? &splitters : NULL);
        std::vector<int> hits(tree.size(), 0);
        for (const ot::Block& b : list) {
            const ot::TreeNode& n  = b.getBlockNode();
            const unsigned int reg = b.getRegularGridLev();
            const size_t want      = size_t(1) << (3 * (reg - n.getLevel()));
            valid = valid &&
                    b.getLocalElementEnd() - b.getLocalElementBegin() == want;
            for (DendroIntL k = b.getLocalElementBegin();
                 k < b.getLocalElementEnd(); k++) {
                valid = valid && tree[k].getLevel() == reg &&
                        (n == tree[k] || n.isAncestor(tree[k]));
                hits[k]++;
            }
            blocks.insert({n.minX(), n.minY(), n.minZ(), n.getLevel(), reg});
        }
        for (size_t k = cuts[r]; k < cuts[r + 1]; k++)
            valid = valid && hits[k] == 1;
    }
    return valid;
}

bool isMirrorInvariant(const std::set<BlockKey>& blocks) {
    for (const BlockKey& b : blocks)
        if (!blocks.count(mirrorKey(b))) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    _InitializeHcurve(m_uiDim);
    m_uiMaxDepth = maxDepth;
    int failures = 0;
    auto check   = [&](bool ok, const char* what) {
        printf("    %-56s %s\n", what, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    };

    const std::vector<ot::TreeNode> sym  = buildTree(false);
    const std::vector<ot::TreeNode> asym = buildTree(true);
    std::set<BlockKey> octs;
    for (const ot::TreeNode& o : sym)
        octs.insert({o.minX(), o.minY(), o.minZ(), o.getLevel(), o.getLevel()});
    check(isMirrorInvariant(octs) && sym.size() > 512,
          "fixture: octree is mirror-symmetric and refined");

    std::mt19937 rng(20261228);
    int mirrorValid = 0, mirrorSym = 0, oldValid = 0, oldAsym = 0,
        asymValid    = 0;
    const int trials = 200;
    for (int t = 0; t < trials; t++) {
        const size_t npes = 2 + t % 15;
        for (const std::vector<ot::TreeNode>* tree : {&sym, &asym}) {
            std::vector<size_t> cuts = {0, tree->size()};
            std::uniform_int_distribution<size_t> pick(1, tree->size() - 1);
            while (cuts.size() < npes + 1) {
                const size_t c = pick(rng);
                if (std::find(cuts.begin(), cuts.end(), c) == cuts.end())
                    cuts.push_back(c);
            }
            std::sort(cuts.begin(), cuts.end());
            std::set<BlockKey> blocks;
            if (tree == &asym) {
                asymValid += decompose(*tree, cuts, true, blocks);
                continue;
            }
            mirrorValid += decompose(*tree, cuts, true, blocks);
            mirrorSym += isMirrorInvariant(blocks);
            std::set<BlockKey> old;
            oldValid += decompose(*tree, cuts, false, old);
            oldAsym += !isMirrorInvariant(old);
        }
    }
    std::set<BlockKey> one;
    const bool oneValid = decompose(sym, {0, sym.size()}, true, one);
    printf(
        "    %d cuts: mirror rule valid %d, mirror-invariant %d; default rule "
        "valid %d, not invariant %d; asymmetric tree valid %d\n",
        trials, mirrorValid, mirrorSym, oldValid, oldAsym, asymValid);
    check(oldValid == trials && oldAsym > 0,
          "fixture: default rule is valid and breaks the mirror");
    check(mirrorValid == trials, "mirror rule: blocks cover each octant once");
    check(mirrorSym == trials,
          "mirror rule: blocks are mirror-invariant for every cut");
    check(oneValid && isMirrorInvariant(one),
          "mirror rule, one rank: valid and invariant");
    check(asymValid == trials,
          "mirror rule, asymmetric octree: valid for every cut");

    printf("testOctree2BlockMirror: %s\n", failures ? "FAIL" : "PASS");
    MPI_Finalize();
    return failures ? 1 : 0;
}
