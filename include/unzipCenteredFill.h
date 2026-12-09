/**
 * @file unzipCenteredFill.h
 * @brief Centered 2:1 ghost fill: off-lattice fine unzip slots from centered 1D
 * sweeps over coarse-lattice values (the coarse neighbor and the block's own
 * even nodes), replacing full-degree element interpolation. Unzip only.
 */
#pragma once
#ifdef DENDRO_UNZIP_CENTERED_FILL

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// compile-time SIMD from the target arch; DENDRO_CF_NO_SIMD forces the scalar path
#if !defined(DENDRO_CF_NO_SIMD) && defined(__AVX512F__)
#define DENDRO_CF_AVX512 1
#include <immintrin.h>
#elif !defined(DENDRO_CF_NO_SIMD) && defined(__AVX2__) && defined(__FMA__)
#define DENDRO_CF_AVX2 1
#include <immintrin.h>
#endif

#ifndef DENDRO_UNZIP_CENTERED_DEGREE
#error "DENDRO_UNZIP_CENTERED_DEGREE is set by CMake with DENDRO_UNZIP_CENTERED_FILL"
#endif

namespace ot {

/** Per-block replay plan; positions index a scratch box with strides (1, bx, bx*by). */
struct CenteredFillBlockPlan {
    unsigned int blk = 0;
    unsigned int bx = 0, by = 0, bz = 0;
    // lattice inputs from the block's unzip buffer (inside the padded box)
    std::vector<uint32_t> gOutBox, gOutIdx;
    // ... and from coarser elements (nodes outside the padded box)
    // lattice inputs outside it, read straight from the zipped vector
    std::vector<uint32_t> gCgBox, gCgIdx;
    // lattice inputs at hanging nodes: sparse combinations of zipped values (CSR)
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

/** Replay kernels: scratch box laid out [position][L], L variables per pass (one SIMD register). */
namespace cf {

/** Portable lanes: a*b + c as separate multiply and add; SIMD lanes fuse it (results differ at roundoff). */
template <class T>
struct Lanes {
    static constexpr unsigned L = 4;
    struct V {
        T x[L];
    };
    static V zero() { return V{}; }
    static V load(const T* p) {
        V r;
        for (unsigned i = 0; i < L; i++) r.x[i] = p[i];
        return r;
    }
    static V gather(const T* const* b, std::size_t i) {
        V r;
        for (unsigned v = 0; v < L; v++) r.x[v] = b[v][i];
        return r;
    }
    static void store(T* p, const V& a) {
        for (unsigned i = 0; i < L; i++) p[i] = a.x[i];
    }
    static V fma(V a, double w, const V& x) {
        for (unsigned i = 0; i < L; i++) a.x[i] += w * x.x[i];
        return a;
    }
};

#if defined(DENDRO_CF_AVX512) || defined(DENDRO_CF_AVX2)
#ifndef DENDRO_CF_NR
// TODO: fix NR once BYU/laptop timings pick one, then drop the switch
#define DENDRO_CF_NR 1  // registers per position (variables per pass = NR * register width)
#endif
#if defined(DENDRO_CF_AVX512)
typedef __m512d CFReg;
constexpr unsigned kRegW = 8;
#define CF_ZERO() _mm512_setzero_pd()
#define CF_LOAD(p) _mm512_load_pd(p)
#define CF_STORE(p, a) _mm512_store_pd(p, a)
#define CF_FMA(a, w, x) _mm512_fmadd_pd(_mm512_set1_pd(w), x, a)
#define CF_SET(b, i, o) \
    _mm512_set_pd(b[(o) + 7][i], b[(o) + 6][i], b[(o) + 5][i], b[(o) + 4][i], b[(o) + 3][i], \
                  b[(o) + 2][i], b[(o) + 1][i], b[(o)][i])
#else
typedef __m256d CFReg;
constexpr unsigned kRegW = 4;
#define CF_ZERO() _mm256_setzero_pd()
#define CF_LOAD(p) _mm256_load_pd(p)
#define CF_STORE(p, a) _mm256_store_pd(p, a)
#define CF_FMA(a, w, x) _mm256_fmadd_pd(_mm256_set1_pd(w), x, a)
#define CF_SET(b, i, o) _mm256_set_pd(b[(o) + 3][i], b[(o) + 2][i], b[(o) + 1][i], b[(o)][i])
#endif
template <>
struct Lanes<double> {
    static constexpr unsigned NR = DENDRO_CF_NR;
    static constexpr unsigned L  = NR * kRegW;
    struct V {
        CFReg r[NR];
    };
    static V zero() {
        V a;
        for (unsigned j = 0; j < NR; j++) a.r[j] = CF_ZERO();
        return a;
    }
    static V load(const double* p) {
        V a;
        for (unsigned j = 0; j < NR; j++) a.r[j] = CF_LOAD(p + j * kRegW);
        return a;
    }
    static V gather(const double* const* b, std::size_t i) {
        V a;
        for (unsigned j = 0; j < NR; j++) a.r[j] = CF_SET(b, i, j * kRegW);
        return a;
    }
    static void store(double* p, const V& a) {
        for (unsigned j = 0; j < NR; j++) CF_STORE(p + j * kRegW, a.r[j]);
    }
    static V fma(V a, double w, const V& x) {
        for (unsigned j = 0; j < NR; j++) a.r[j] = CF_FMA(a.r[j], w, x.r[j]);
        return a;
    }
};
#endif

constexpr std::size_t kPF = 32;  // gather prefetch distance (entries)
constexpr unsigned kU = 4;  // independent sweep outputs in flight (hides the FMA chain latency)

/** One run: dst[e] = sum_k w[k] * dst[e] shifted by s0 + k * st2 (elements), e < len. */
template <class T>
inline void sweepRun(T* dst, std::size_t stp, unsigned len, const double* w, std::ptrdiff_t s0,
                     std::ptrdiff_t st2) {
    typedef Lanes<T> K;
    constexpr unsigned D = DENDRO_UNZIP_CENTERED_DEGREE;
    unsigned e = 0;
    for (; e + kU <= len; e += kU) {
        typename K::V acc[kU];
        const T* src[kU];
        for (unsigned u = 0; u < kU; u++) {
            acc[u] = K::zero();
            src[u] = dst + (std::size_t)u * stp + s0;
        }
#pragma GCC unroll 16
        for (unsigned k = 0; k <= D; k++) {
            for (unsigned u = 0; u < kU; u++) {
                acc[u] = K::fma(acc[u], w[k], K::load(src[u]));
                src[u] += st2;
            }
        }
        for (unsigned u = 0; u < kU; u++) K::store(dst + (std::size_t)u * stp, acc[u]);
        dst += kU * stp;
    }
    for (; e < len; e++, dst += stp) {
        typename K::V acc = K::zero();
        const T* src = dst + s0;
#pragma GCC unroll 16
        for (unsigned k = 0; k <= D; k++, src += st2) acc = K::fma(acc, w[k], K::load(src));
        K::store(dst, acc);
    }
}

/** Replay one block plan for variables [v0, v0 + vb) into box (aligned, bx*by*bz*L). */
template <class T>
inline void replayBlock(const CenteredFillBlockPlan& P, T* box, const T* const* iv,
                        T* const* ov, unsigned vb, const double* W,
                        const int* S0) {
    typedef Lanes<T> K;
    constexpr unsigned L = K::L;
    constexpr unsigned D = DENDRO_UNZIP_CENTERED_DEGREE;
    const std::ptrdiff_t stride[3] = {1, (std::ptrdiff_t)P.bx, (std::ptrdiff_t)P.bx * P.by};
    const std::size_t nO = P.gOutBox.size(), nC = P.gCgBox.size();
    for (std::size_t g = 0; g < nO; g++) {
        if (g + kPF < nO)
            for (unsigned v = 0; v < L; v++) __builtin_prefetch(ov[v] + P.gOutIdx[g + kPF]);
        K::store(box + (std::size_t)P.gOutBox[g] * L, K::gather(ov, P.gOutIdx[g]));
    }
    for (std::size_t g = 0; g < nC; g++) {
        if (g + kPF < nC)
            for (unsigned v = 0; v < L; v++) __builtin_prefetch(iv[v] + P.gCgIdx[g + kPF]);
        K::store(box + (std::size_t)P.gCgBox[g] * L, K::gather(iv, P.gCgIdx[g]));
    }
    for (std::size_t g = 0; g < P.gHBox.size(); g++) {
        typename K::V acc = K::zero();
        for (uint32_t c = P.gHOff[g]; c < P.gHOff[g + 1]; c++)
            acc = K::fma(acc, P.gHW[c], K::gather(iv, P.gHIdx[c]));
        K::store(box + (std::size_t)P.gHBox[g] * L, acc);
    }
    for (int h = 0; h < 3; h++) {
        const std::ptrdiff_t st2 = 2 * stride[h] * (std::ptrdiff_t)L;
        for (std::size_t r = 0; r < P.runStart[h].size(); r++) {
            const unsigned int ws = P.runW[h][r];
            sweepRun(box + (std::size_t)P.runStart[h][r] * L, (std::size_t)P.runStep[h][r] * L,
                     P.runLen[h][r], W + (std::size_t)ws * (D + 1),
                     (std::ptrdiff_t)S0[ws] * stride[h] * (std::ptrdiff_t)L, st2);
        }
    }
    alignas(64) T tmp[L];
    for (std::size_t t = 0; t < P.tBox.size(); t++) {
        K::store(tmp, K::load(box + (std::size_t)P.tBox[t] * L));
        for (unsigned v = 0; v < vb; v++) ov[v][P.tIdx[t]] = tmp[v];
    }
}

#undef CF_ZERO
#undef CF_LOAD
#undef CF_STORE
#undef CF_FMA
#undef CF_SET

}  // namespace cf

}  // namespace ot

#endif  // DENDRO_UNZIP_CENTERED_FILL
