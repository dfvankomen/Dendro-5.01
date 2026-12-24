/**
 * @brief Wave modes of exact harmonics, with a level jump along the z axis.
 * Oracle: -2Ylm from Goldberg's formula, not the table under test; and the
 * mirror symmetry of the modes of a mirror-symmetric field. Catches a frame that
 * turns with phi (second order only) and one-sided handling of the equator.
 */
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "gw_extract.h"
#include "meshUtils.h"
#include "octUtils.h"

namespace {

constexpr double L                     = 16.0;  // half the box
const std::vector<double> RADII        = {6.0, 8.0, 10.3};
const std::vector<unsigned int> LMODES = {2, 3, 4, 5, 8};

double fact(int n) { return std::tgamma(n + 1.0); }

// -2Ylm(theta, 0)
double harmonic(int l, int m, double theta) {
    const double c = std::cos(theta / 2), s = std::sin(theta / 2);
    double sum = 0.0;
    for (int k = std::max(0, m - 2); k <= std::min(l + m, l - 2); k++)
        sum += (k % 2 ? -1.0 : 1.0) * std::pow(c, 2 * l + m - 2 - 2 * k) *
               std::pow(s, 2 * k + 2 - m) /
               (fact(k) * fact(l + m - k) * fact(l - 2 - k) * fact(k + 2 - m));
    return sum * std::sqrt((2 * l + 1) / (4 * M_PI) * fact(l + m) *
                           fact(l - m) * fact(l + 2) * fact(l - 2));
}

// largest mode error for Psi4 = -2Ylm; with `mirror`, Psi4 = -2Ylm + (-1)^l
// -2Yl-m, and the largest difference between modes that z -> -z exchanges
double worstMode(ot::Mesh* mesh, int l, int m, int rank, bool mirror = false) {
    const double top = (double)(1u << m_uiMaxDepth);
    const auto psi4  = [&](double gx, double gy, double gz) {
        const double x = gx / top * 2 * L - L, y = gy / top * 2 * L - L,
                     z   = gz / top * 2 * L - L;
        const double rho = std::hypot(x, y);
        // the axis holds the value of the phi = 0 frame; phi of (0, 0) is 0
        const double phi = rho < 1e-7 ? 0.0 : std::atan2(y, x);
        const double theta = std::atan2(rho, z);
        std::complex<double> value =
            std::polar(1.0, m * phi) * harmonic(l, m, theta);
        if (mirror)
            value += (l % 2 ? -1.0 : 1.0) * std::polar(1.0, -m * phi) *
                     harmonic(l, -m, theta);
        return value;
    };
    const std::function<double(double, double, double)>
        re = [&](double x, double y, double z) { return psi4(x, y, z).real(); },
        im = [&](double x, double y, double z) { return psi4(x, y, z).imag(); };
    double* field[2]       = {mesh->createVector(re), mesh->createVector(im)};
    const std::string name = "testGwPole";
    for (double* f : field) mesh->performGhostExchange(f);

    dendro_gr::GWExtractionConfig cfg;
    cfg.psi4_real_idx = 0;
    cfg.psi4_imag_idx = 1;
    cfg.radii         = RADII;
    cfg.l_modes       = LMODES;
    cfg.file_prefix   = name;
    for (int d = 0; d < 3; d++) {
        cfg.compd_min[d]  = -L;
        cfg.compd_max[d]  = L;
        cfg.octree_min[d] = 0;
        cfg.octree_max[d] = top;
    }
    cfg.output_precision = 16;
    // extraction appends, so files left by a run that was stopped must go
    if (!rank)
        for (const auto& f : std::filesystem::directory_iterator("."))
            if (f.path().filename().string().rfind(name + "_GW_", 0) == 0)
                std::filesystem::remove(f.path());
    dendro_gr::extractFarFieldPsi4(mesh, (const double**)field, 1, 0.0, cfg);
    for (double* f : field) delete[] f;

    double worst = 0.0;
    std::vector<std::complex<double>> modes;
    if (!rank)
        for (const int ll : LMODES) {
            modes.assign((2 * ll + 1) * RADII.size(), 0.0);
            for (int mm = -ll; mm <= ll; mm++) {
                const std::string file = name + "_GW_l" + std::to_string(ll) +
                                         "_m" + std::to_string(mm) + ".dat";
                std::ifstream in(file);
                double step, time;
                in >> step >> time;
                for (size_t r = 0; r < RADII.size(); r++) {
                    std::complex<double> got(HUGE_VAL, 0.0);
                    in >> got;
                    modes[(mm + ll) * RADII.size() + r] = got;
                    if (mirror) continue;
                    const double want = (ll == l && mm == m) ? 1.0 : 0.0;
                    worst             = std::max(worst, std::abs(got - want));
                }
                std::filesystem::remove(file);
            }
            for (int mm = 0; mirror && mm <= ll; mm++)
                for (size_t r = 0; r < RADII.size(); r++) {
                    const double diff =
                        std::abs(modes[(ll + mm) * RADII.size() + r] -
                                 (ll % 2 ? -1.0 : 1.0) *
                                     std::conj(modes[(ll - mm) * RADII.size() +
                                                     r]));
                    worst = std::isfinite(diff) ? std::max(worst, diff)
                                                : HUGE_VAL;
                }
        }
    if (!rank) std::filesystem::remove(name + "_GW_L2.dat");
    MPI_Bcast(&worst, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    m_uiMaxDepth = 10;
    _InitializeHcurve(m_uiDim);
    std::cout.setstate(std::ios::failbit);  // the mesh code is chatty

    // the m that reach the north pole, the south pole, and neither
    const std::vector<std::pair<int, int>> modes = {
        {2, 2}, {2, -2}, {3, 2}, {4, -2}, {2, 1}, {3, -3}, {2, 0}};
    std::vector<double> err[2];
    double broken = 0.0;  // on the coarse mesh, where interpolation errs most
    for (unsigned int lev = 0; lev < 2; lev++) {
        std::vector<ot::TreeNode> octree;
        createRegularOctree(octree, 3 + lev, m_uiDim, m_uiMaxDepth,
                            MPI_COMM_WORLD);
        // the half with x > 0 is one level finer
        std::vector<ot::TreeNode> mixed;
        const unsigned int half = 1u << (m_uiMaxDepth - 1);
        for (const auto& oct : octree)
            if (oct.getX() >= half)
                oct.addChildren(mixed);
            else
                mixed.push_back(oct);
        ot::Mesh* mesh =
            ot::createMesh(mixed.data(), mixed.size(), 6, MPI_COMM_WORLD, 0,
                           ot::SM_TYPE::FDM, 1, 0.1, 2);
        mesh->setDomainBounds(Point(-L, -L, -L), Point(L, L, L));
        for (const auto& [l, m] : modes)
            err[lev].push_back(worstMode(mesh, l, m, rank));
        if (!lev)
            for (const auto& [l, m] : {std::pair{2, 2}, {2, 1}, {3, 3}, {4, 4}})
                broken = std::max(broken, worstMode(mesh, l, m, rank, true));
        delete mesh;
    }

    // absolute, for modes of size 1; measured 9e-15
    int failures = broken < 1e-13 ? 0 : 1;
    if (!rank)
        fprintf(stderr, "%s mirror symmetry of the modes: off by %.1e\n",
                failures ? "FAIL" : "ok  ", broken);
    for (size_t n = 0; n < modes.size(); n++) {
        const bool ok = err[1][n] < 1e-5 && err[0][n] > 32 * err[1][n];
        if (!ok) failures++;
        if (!rank)
            fprintf(stderr, "%s Psi4 = -2Y(%d,%d): error %.1e, then %.1e\n",
                    ok ? "ok  " : "FAIL", modes[n].first, modes[n].second,
                    err[0][n], err[1][n]);
    }
    if (!rank)
        fprintf(stderr, "%s testGwPole: %d wrong\n",
                failures ? "FAILED" : "PASS", failures);
    MPI_Finalize();
    return failures ? 1 : 0;
}
