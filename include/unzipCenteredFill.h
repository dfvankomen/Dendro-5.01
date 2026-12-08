/**
 * @file unzipCenteredFill.h
 * @brief Centered 2:1 ghost fill: off-lattice fine unzip slots from centered 1D
 * sweeps over coarse-lattice values (the coarse neighbor and the block's own
 * even nodes), replacing full-degree element interpolation. Unzip only.
 */
#pragma once
#ifdef DENDRO_UNZIP_CENTERED_FILL

#include <cstdint>
#include <vector>

#ifndef DENDRO_UNZIP_CENTERED_DEGREE
#error "DENDRO_UNZIP_CENTERED_DEGREE is set by CMake with DENDRO_UNZIP_CENTERED_FILL"
#endif

namespace ot {

/** Per-block replay plan; positions index a scratch box with strides (1, bx, bx*by). */
struct CenteredFillBlockPlan {
    unsigned int blk = 0;
    unsigned int bx = 0, by = 0, bz = 0;
    // coarse-lattice inputs: from the block's own unzip buffer ...
    std::vector<uint32_t> gOutBox, gOutIdx;
    // ... and from coarser elements (nodes outside the padded box)
    // ... read straight from the zipped vector where that equals the element value ...
    std::vector<uint32_t> gCgBox, gCgIdx;
    // ... else (hanging nodes) as a sparse combination of zipped values, CSR
    std::vector<uint32_t> gHBox, gHOff, gHIdx;
    std::vector<double> gHW;
    // sweeps per direction as runs: entries start + e * step (e < len), one weight set
    std::vector<uint32_t> runStart[3], runStep[3];
    std::vector<uint16_t> runLen[3], runW[3];
    // results copied back: box position -> unzip offset within the block
    std::vector<uint32_t> tBox, tIdx;
};

/** Lagrange weights at 0 for nodes s0, s0+2, ..., s0+2d (s0 odd); id = (s0 + 2d + 1) / 2. */
struct CenteredFillWeights {
    unsigned int deg = 0;
    std::vector<int> s0;
    std::vector<double> w;  // (deg + 1) per set
    void build(unsigned int d) {
        deg = d;
        const int nset = 2 * (int)d + 1;
        s0.resize(nset);
        w.assign((std::size_t)nset * (d + 1), 0.0);
        for (int id = 0; id < nset; id++) {
            const int s = 2 * id - 2 * (int)d - 1;
            s0[id]      = s;
            for (unsigned int k = 0; k <= d; k++) {
                double v       = 1.0;
                const double xk = s + 2.0 * k;
                for (unsigned int m = 0; m <= d; m++)
                    if (m != k) v *= (0.0 - (s + 2.0 * m)) / (xk - (s + 2.0 * m));
                w[(std::size_t)id * (d + 1) + k] = v;
            }
        }
    }
    static int id_of(int first, unsigned int d) { return (first + 2 * (int)d + 1) / 2; }
};

}  // namespace ot

#endif  // DENDRO_UNZIP_CENTERED_FILL
