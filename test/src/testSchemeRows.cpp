/**
 * @brief Every row of every registered compact scheme is exact for low powers,
 * which a coefficient slip above 1e-6 of its row breaks. Oracle: row i of
 * P u' = Q u holds for u = (x - x_i)^k, walls to degree 4, interior to the
 * order in the scheme's name (one more for a second derivative). Every
 * derivative row of BorisO6Eta, all closures, is held to roundoff.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "derivatives.h"
#include "derivatives/derivs_factory.h"

using namespace dendroderivs;
using Row = std::vector<double>;

namespace {

// relative to the row's terms; shipped rows that are right stay below 1e-7
constexpr double TOL                    = 1e-6;
constexpr int WALL_DEGREE               = 4;

// BorisO6Eta's rows are fractions or computed from a tuned coefficient, all of
// order 6: only roundoff is left (6e-17), and a slip in the 15th digit is above
// this
constexpr double ETA_TOL                = 2.5e-16;
constexpr int ETA_DEGREE                = 6;

// FIXME: wall rows inconsistent as shipped, correct coefficients not known
// (KIM416: kept as it was, KIM416_KIMH has the corrected rows)
const std::set<std::string> KNOWN_WRONG = {
    "KIM416", "KIMBYU_12", "B4_1",  "B4_2",  "2B4_1", "2B6_1", "2B6_2",
    "2B6_3",  "2B6_4",     "2B6_5", "2B6_6", "2B6_7", "2B6_8", "2B6_9"};

// KIMBYU_17 throws by design
const std::set<std::string> NOT_BUILDABLE = {"KIMBYU_17"};

// d-th derivative of s^k at s
double powDeriv(double s, int k, int d) {
    double c = 1.0;
    for (int i = 0; i < d; i++) c *= k - i;
    return k < d ? 0.0 : c * std::pow(s, k - d);
}

// worst relative residual of one row over s^0 .. s^degree; pc, qc: own columns
double rowResidual(const Row& p, int pc, const Row& q, int qc, int d,
                   int degree) {
    double worst = 0.0;
    for (int k = 0; k <= degree; k++) {
        double sum = 0.0, size = 0.0;
        const auto add = [&](double t) { sum += t, size += std::fabs(t); };
        for (int j = 0; j < (int)p.size(); j++)
            add(p[j] * powDeriv(j - pc, k, d));
        for (int j = 0; j < (int)q.size(); j++)
            add(-q[j] * powDeriv(j - qc, k, 0));
        if (std::isnan(sum)) return HUGE_VAL;
        if (size > 0.0) worst = std::max(worst, std::fabs(sum) / size);
    }
    return worst;
}

// worst wall row; createMatrix fills a row missing on one side with the
// interior
double wallResidual(const std::vector<Row>& P, const Row& pIn,
                    const std::vector<Row>& Q, const Row& qIn, int d,
                    int degree) {
    double worst   = P.empty() && Q.empty() ? HUGE_VAL : 0.0;
    const size_t n = std::max(P.size(), Q.size());
    for (size_t r = 0; r < n; r++) {
        const bool p = r < P.size(), q = r < Q.size();
        worst =
            std::max(worst, rowResidual(p ? P[r] : pIn, p ? r : pIn.size() / 2,
                                        q ? Q[r] : qIn, q ? r : qIn.size() / 2,
                                        d, degree));
    }
    return worst;
}

// reads the protected rows
template <unsigned int D>
struct Peek : MatrixCompactDerivs<D> {
    static const MatrixDiagonalEntries* rows(const MatrixCompactDerivs<D>& m) {
        return m.*(&Peek::diagEntries);
    }
};

// worst wall row of BorisO6Eta's closures 2 and 3, which follow pw unit rows
double etaClosureResidual() {
    const unsigned int eo = 8, pw = eo / 2;
    double worst          = 0.0;
    for (unsigned int id : {2u, 3u}) {
        const auto deriv =
            get_first_order_registry().at("BorisO6Eta")(eo, "none", {}, {}, id);
        const auto& e = *Peek<1>::rows(
            dynamic_cast<const MatrixCompactDerivs<1>&>(*deriv));
        worst = std::max(
            {worst,
             rowResidual(e.PDiagBoundary.at(pw), pw, e.QDiagBoundary.at(pw), pw,
                         1, ETA_DEGREE),
             rowResidual(e.PDiagBoundaryLower.at(pw), pw,
                         e.QDiagBoundaryLower.at(pw), pw, 1, ETA_DEGREE)});
    }
    return worst;
}

struct Counts {
    int checked = 0, skipped = 0, failed = 0, known = 0;
};

template <unsigned int D, class Registry>
void checkRegistry(const Registry& registry, Counts& n) {
    for (const auto& [name, create] : registry) {
        if (NOT_BUILDABLE.count(name)) continue;
        // element order 8 fits every scheme
        const auto deriv = create(8, "none", {}, {}, 1);
        const auto* m    = dynamic_cast<MatrixCompactDerivs<D>*>(deriv.get());
        const auto* e    = m ? Peek<D>::rows(*m) : nullptr;
        if (!e) {
            n.skipped++;
            continue;
        }

        const bool eta        = name == "BorisO6Eta";
        const int wallDegree  = eta ? ETA_DEGREE : WALL_DEGREE;
        const double tol      = eta ? ETA_TOL : TOL;
        const int degree      = scheme_order_of_accuracy(name, 4) + D - 1;
        const double interior = rowResidual(
            e->PDiagInterior, e->PDiagInterior.size() / 2, e->QDiagInterior,
            e->QDiagInterior.size() / 2, D, degree);
        const double wall =
            std::max(wallResidual(e->PDiagBoundary, e->PDiagInterior,
                                  e->QDiagBoundary, e->QDiagInterior, D,
                                  wallDegree),
                     wallResidual(e->PDiagBoundaryLower, e->PDiagInterior,
                                  e->QDiagBoundaryLower, e->QDiagInterior, D,
                                  wallDegree));
        const bool known = KNOWN_WRONG.count(name) > 0;
        n.checked++;
        n.known += known;
        if (interior < tol && (wall < tol) != known) continue;
        n.failed++;
        std::printf(
            "FAIL %s (derivative %u): interior %.1e, wall %.1e%s\n",
            name.c_str(), D, interior, wall,
            known && wall < tol ? ", fixed: drop it from KNOWN_WRONG" : "");
    }
}

}  // namespace

int main() {
    initialize_derivatives();
    Counts n;
    checkRegistry<1>(get_first_order_registry(), n);
    checkRegistry<2>(get_second_order_registry(), n);
    const double closure = etaClosureResidual();
    if (!(closure < ETA_TOL)) {
        n.failed++;
        std::printf("FAIL BorisO6Eta closures 2 and 3: %.1e\n", closure);
    }
    const bool ok = n.failed == 0 && n.known == (int)KNOWN_WRONG.size();
    std::printf(
        "%s testSchemeRows: %d schemes, %d without rows, %d failed, "
        "%d known wrong\n",
        ok ? "PASS" : "FAILED", n.checked, n.skipped, n.failed, n.known);
    return ok ? 0 : 1;
}
