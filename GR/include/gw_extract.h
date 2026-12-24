/**
 * @file gw_extract.h
 * @brief Gravitational wave extraction via Psi4 decomposition.
 *
 * @author Milinda Fernando (original), refactored for generic use.
 *
 * Extracts gravitational wave content by interpolating Psi4 to
 * extraction spheres and decomposing into spin-weighted spherical
 * harmonic (l,m) modes. Theory-agnostic -- just needs mesh + Psi4.
 *
 * Based on: "Extraction of Gravitational Waves in Numerical Relativity"
 *           https://arxiv.org/abs/1606.02532
 */

#ifndef DENDRO_GR_GWEXTRACT_H
#define DENDRO_GR_GWEXTRACT_H

#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "daUtils.h"
#include "dendro.h"
#include "mesh.h"
#include "point.h"

#include "gwConfig.h"

namespace dendro_gr {

// lebedev quadrature points and SWSH values
#include "nrswsh.h"

/**
 * @brief Index of mode (l, m) in the shipped LEBEDEV_SWSH table.
 *
 * The table stores l = 2 .. lmax contiguously with (2l+1) entries each, so the
 * modes preceding l number sum_{l'=2}^{l-1}(2l'+1) = l*l - 4.
 *
 * @param l polar mode, >= 2
 * @param m_shifted azimuthal index in [0, 2l], i.e. m + l
 */
inline unsigned int swshTableIndex(unsigned int l, unsigned int m_shifted) {
    return (l * l - 4u) + m_shifted;
}

/**
 * @brief exp(2 i phi) of a point, and 1 on the z axis, where phi has no value.
 */
inline DendroComplex axisPhase(double x, double y) {
    const double rho = std::hypot(x, y);
    if (rho < 1e-6) return DendroComplex(1.0, 0.0);
    const DendroComplex e(x / rho, y / rho);
    return e * e;
}

/**
 * @brief Psi4 in frames that do not turn with phi, one for each pole.
 *
 * Psi4 is computed in the (r, theta, phi) frame, which turns with phi, so it
 * jumps across the z axis and interpolates there at second order only. Its
 * product with exp(-2 i phi) is smooth away from the south pole, and with
 * exp(+2 i phi) away from the north pole, up to the small part of the tetrad's
 * turn that comes from the metric's own distortion of angles.
 *
 * @param real, imag Psi4 with its ghost nodes filled. Nodes on the z axis must
 * hold the value of the phi = 0 frame.
 * @param[out] north, south real and imaginary parts, set on the nodes that
 * interpolation on the local elements reads.
 */
template <typename T>
void poleSmoothPsi4(const ot::Mesh* mesh, const T* real, const T* imag,
                    const GWExtractionConfig& config,
                    std::vector<T> (&north)[2], std::vector<T> (&south)[2]) {
    const unsigned int nPe      = mesh->getNumNodesPerElement();
    const double order          = mesh->getElementOrder();
    const unsigned int* cg      = mesh->getE2NMapping().data();
    const unsigned int* dg      = mesh->getE2NMapping_DG().data();
    const ot::TreeNode* octants = mesh->getAllElements().data();
    const size_t dof            = mesh->getDegOfFreedom();

    double scale[2];
    for (unsigned int d = 0; d < 2; d++)
        scale[d] = (config.compd_max[d] - config.compd_min[d]) /
                   (config.octree_max[d] - config.octree_min[d]);
    for (unsigned int c = 0; c < 2; c++) {
        north[c].assign(dof, T(0));
        south[c].assign(dof, T(0));
    }

    for (size_t n = (size_t)mesh->getElementLocalBegin() * nPe;
         n < (size_t)mesh->getElementLocalEnd() * nPe; n++) {
        unsigned int owner, i, j, k;
        mesh->dg2eijk(dg[n], owner, i, j, k);
        const double h =
            (1u << (m_uiMaxDepth - octants[owner].getLevel())) / order;
        const double x =
            config.compd_min[0] +
            scale[0] * (octants[owner].getX() + i * h - config.octree_min[0]);
        const double y =
            config.compd_min[1] +
            scale[1] * (octants[owner].getY() + j * h - config.octree_min[1]);
        const DendroComplex e = axisPhase(x, y);
        const DendroComplex psi4(real[cg[n]], imag[cg[n]]);
        const DendroComplex up = psi4 * std::conj(e), down = psi4 * e;
        north[0][cg[n]] = up.real();
        north[1][cg[n]] = up.imag();
        south[0][cg[n]] = down.real();
        south[1][cg[n]] = down.imag();
    }
}

/**
 * @brief Extract far-field Psi4 at extraction spheres and decompose into
 *        spin-weighted spherical harmonic modes.
 *
 * Nodes on the z axis must hold Psi4 of the phi = 0 frame (poleSmoothPsi4).
 *
 * @param mesh Active mesh.
 * @param cVar Constraint variable array (indexed by constraint enum).
 * @param timestep Current timestep number.
 * @param time Current simulation time.
 * @param config Extraction configuration (radii, l-modes, Psi4 indices, etc.).
 */
template <typename T>
void extractFarFieldPsi4(const ot::Mesh* mesh, const T** cVar,
                         unsigned int timestep, double time,
                         const GWExtractionConfig& config) {

    const unsigned int rankActive = mesh->getMPIRank();
    const unsigned int npesActive = mesh->getMPICommSize();
    MPI_Comm commActive = mesh->getMPICommunicator();
    const unsigned int globalRank = mesh->getMPIRankGlobal();

    const unsigned int numRadii = config.radii.size();
    const unsigned int numLModes = config.l_modes.size();

    // count total (l,m) modes
    unsigned int totalModes = 0;
    for (unsigned int l = 0; l < numLModes; l++)
        totalModes += 2 * config.l_modes[l] + 1;

    const unsigned int TOTAL_MODES = totalModes;

    // nothing configured to extract -- bail before lmOffset[0] below, which
    // would index an empty vector
    if (!numRadii || !numLModes) return;

    // allocate coefficient arrays
    DendroComplex* swsh_coeff = new DendroComplex[numRadii * TOTAL_MODES];
    DendroComplex* swsh_coeff_g = new DendroComplex[numRadii * TOTAL_MODES];

    std::vector<unsigned int> lmCounts(numLModes);
    std::vector<unsigned int> lmOffset(numLModes);

    for (unsigned int l = 0; l < numLModes; l++)
        lmCounts[l] = 2 * config.l_modes[l] + 1;

    lmOffset[0] = 0;
    omp_par::scan(&(*(lmCounts.begin())), &(*(lmOffset.begin())), numLModes);

    // psi4 L2 norms per radius
    std::vector<double> psi4L2R(numRadii, 0);
    std::vector<double> psi4L2I(numRadii, 0);
    std::vector<double> psi4L2R_g(numRadii, 0);
    std::vector<double> psi4L2I_g(numRadii, 0);

    if (mesh->isActive()) {
        const unsigned int numPts = LEBEDEV_NUM_PTS;

        std::vector<double> domain_coords(3 * numPts);
        std::vector<double> psi4_real(numPts);
        std::vector<double> psi4_imag(numPts);
        std::vector<unsigned int> validIndex;

        std::vector<T> north[2], south[2];
        poleSmoothPsi4(mesh, cVar[config.psi4_real_idx],
                       cVar[config.psi4_imag_idx], config, north, south);

        // domain bounds for interpolation
        Point grid_limits[2];
        Point domain_limits[2];

        grid_limits[0] = Point(config.octree_min[0], config.octree_min[1],
                               config.octree_min[2]);
        grid_limits[1] = Point(config.octree_max[0], config.octree_max[1],
                               config.octree_max[2]);

        domain_limits[0] = Point(config.compd_min[0], config.compd_min[1],
                                 config.compd_min[2]);
        domain_limits[1] = Point(config.compd_max[0], config.compd_max[1],
                                 config.compd_max[2]);

        for (unsigned int k = 0; k < numRadii; k++) {
            // build extraction sphere coordinates
            for (unsigned int pts = 0; pts < numPts; pts++) {
                domain_coords[3 * pts + 0] =
                    config.radii[k] * sin(LEBEDEV_THETA[pts]) * cos(LEBEDEV_PHI[pts]);
                domain_coords[3 * pts + 1] =
                    config.radii[k] * sin(LEBEDEV_THETA[pts]) * sin(LEBEDEV_PHI[pts]);
                domain_coords[3 * pts + 2] =
                    config.radii[k] * cos(LEBEDEV_THETA[pts]);
            }

            // interpolate each hemisphere in its smooth frame, then turn back;
            // the equator takes the mean of both, or modes lose mirror symmetry
            const auto onEquator = [&](unsigned int pts) {
                return std::abs(domain_coords[3 * pts + 2]) <
                       1e-9 * config.radii[k];
            };
            validIndex.clear();
            psi4_real.assign(numPts, 0.0);
            psi4_imag.assign(numPts, 0.0);
            for (const bool isNorth : {true, false}) {
                std::vector<unsigned int> points, valid;
                std::vector<double> coords;
                for (unsigned int pts = 0; pts < numPts; pts++) {
                    if (!onEquator(pts) &&
                        (domain_coords[3 * pts + 2] >= 0.0) != isNorth)
                        continue;
                    points.push_back(pts);
                    coords.insert(coords.end(), &domain_coords[3 * pts],
                                  &domain_coords[3 * pts] + 3);
                }
                std::vector<double> value[2];
                for (unsigned int c = 0; c < 2; c++) {
                    value[c].resize(points.size());
                    valid.clear();
                    ot::da::interpolateToCoords(
                        mesh, (isNorth ? north : south)[c].data(),
                        coords.data(), coords.size(), grid_limits,
                        domain_limits, value[c].data(), valid);
                }
                for (const unsigned int v : valid) {
                    const unsigned int pts = points[v];
                    const DendroComplex psi4 =
                        DendroComplex(value[0][v], value[1][v]) *
                        std::polar(1.0, (isNorth ? 2 : -2) * LEBEDEV_PHI[pts]);
                    const double weight = onEquator(pts) ? 0.5 : 1.0;
                    psi4_real[pts] += weight * psi4.real();
                    psi4_imag[pts] += weight * psi4.imag();
                    if (isNorth || !onEquator(pts)) validIndex.push_back(pts);
                }
            }

            // accumulate L2 norms
            for (unsigned int index = 0; index < validIndex.size(); index++) {
                psi4L2R[k] += psi4_real[validIndex[index]] * psi4_real[validIndex[index]];
                psi4L2I[k] += psi4_imag[validIndex[index]] * psi4_imag[validIndex[index]];
            }

            // project onto SWSH modes
            for (unsigned int l = 0; l < numLModes; l++) {
                for (unsigned int m = 0; m < 2 * config.l_modes[l] + 1; m++) {
                    swsh_coeff[k * TOTAL_MODES + lmOffset[l] + m] = DendroComplex(0.0, 0.0);
                    for (unsigned int index = 0; index < validIndex.size(); index++) {
                        DendroComplex psi4(psi4_real[validIndex[index]],
                                           psi4_imag[validIndex[index]]);
                        // lmOffset indexes the *packed output*; the table is
                        // indexed by the absolute (l,m) slot. these agree only
                        // when l_modes runs 2,3,4,... -- for any other list the
                        // old shared-index form read the wrong harmonic.
                        swsh_coeff[k * TOTAL_MODES + lmOffset[l] + m] +=
                            psi4 *
                            std::conj(
                                LEBEDEV_SWSH[swshTableIndex(config.l_modes[l], m)]
                                            [validIndex[index]]) *
                            LEBEDEV_W[validIndex[index]];
                    }
                    swsh_coeff[k * TOTAL_MODES + lmOffset[l] + m] *= (4 * M_PI);
                }
            }
        }
    }

    // reduce across all MPI ranks
    MPI_Reduce(swsh_coeff, swsh_coeff_g, numRadii * TOTAL_MODES,
               MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, 0, commActive);
    MPI_Reduce(psi4L2R.data(), psi4L2R_g.data(), numRadii,
               MPI_DOUBLE, MPI_SUM, 0, commActive);
    MPI_Reduce(psi4L2I.data(), psi4L2I_g.data(), numRadii,
               MPI_DOUBLE, MPI_SUM, 0, commActive);

    // write output files (rank 0 only)
    if (!globalRank) {
        // L2 norm file
        char fName[256];
        sprintf(fName, "%s_GW_L2.dat", config.file_prefix.c_str());
        std::ofstream fileGW(fName, std::ofstream::app);

        if (timestep == 0) {
            fileGW << "TimeStep\t t\t";
            for (unsigned int r = 0; r < numRadii; r++)
                fileGW << "r=" << config.radii[r] << "\t";
            fileGW << std::endl;
        }

        fileGW << timestep << "\t" << time << "\t";
        for (unsigned int r = 0; r < numRadii; r++) {
            psi4L2R_g[r] = sqrt(psi4L2R_g[r]);
            psi4L2I_g[r] = sqrt(psi4L2I_g[r]);
            fileGW << "(" << psi4L2R_g[r] << "," << psi4L2I_g[r] << ")\t";
        }
        fileGW << std::endl;
        fileGW.close();

        // per-mode files
        for (unsigned int l = 0; l < numLModes; l++) {
            for (unsigned int m = 0; m < 2 * config.l_modes[l] + 1; m++) {
                sprintf(fName, "%s_GW_l%d_m%d.dat", config.file_prefix.c_str(),
                        config.l_modes[l], (int)(m - config.l_modes[l]));
                std::ofstream fileMode(fName, std::ofstream::app);

                if (timestep == 0) {
                    fileMode << "TimeStep\t t\t";
                    for (unsigned int r = 0; r < numRadii; r++)
                        fileMode << "r" << r << "\t";
                    fileMode << std::endl;
                }

                fileMode.precision(config.output_precision);
                fileMode << std::scientific;
                fileMode << timestep << "\t" << time << "\t";
                for (unsigned int r = 0; r < numRadii; r++)
                    fileMode << swsh_coeff_g[r * TOTAL_MODES + lmOffset[l] + m] << "\t";
                fileMode << std::endl;
                fileMode.close();
            }
        }
    }

    delete[] swsh_coeff;
    delete[] swsh_coeff_g;
}

}  // namespace dendro_gr

#endif  // DENDRO_GR_GWEXTRACT_H
