/**
 * @file testDerivsBackToBack.cu
 * @brief Two back-to-back calls of each pencil derivative in one kernel (as
 * the solvers' launch_dir_* kernels make them) must give bitwise the results
 * of single-call launches.
 *
 * Usage: testDerivsBackToBack [nblocks] [repeats]
 */
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "block_gpu.h"
#include "dendro.h"
#include "derivs_cu.cuh"

namespace {

// the NLSM and BSSN launch shapes: 13^3 blocks (pw 3), 13 pencils of 13
constexpr int PW      = 3;
constexpr int PENCILS = 13;
constexpr int PEN_SZ  = 13;
constexpr int N       = 13;
constexpr int BLK_SZ  = N * N * N;

#define CUDA_OK(x)                                                          \
    do {                                                                    \
        cudaError_t e_ = (x);                                               \
        if (e_ != cudaSuccess) {                                            \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                        __FILE__, __LINE__);                                \
            std::exit(2);                                                   \
        }                                                                   \
    } while (0)

// one call per launch: the reference
template <int which>
__global__ void single(DEVICE_REAL* out, const DEVICE_REAL* in,
                       const BlockGPU3D* blk) {
    const int b = blockIdx.z;
    if constexpr (which == 0)
        device::__deriv644_x<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                  in + b * BLK_SZ, blk + b);
    if constexpr (which == 1)
        device::__deriv644_y<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                  in + b * BLK_SZ, blk + b);
    if constexpr (which == 2)
        device::__deriv644_z<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                  in + b * BLK_SZ, blk + b);
    if constexpr (which == 3)
        device::__deriv644_xx<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                   in + b * BLK_SZ, blk + b);
    if constexpr (which == 4)
        device::__deriv644_yy<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                   in + b * BLK_SZ, blk + b);
    if constexpr (which == 5)
        device::__deriv644_zz<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                   in + b * BLK_SZ, blk + b);
    if constexpr (which == 6)
        device::__ko_deriv42_x<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                    in + b * BLK_SZ, blk + b);
    if constexpr (which == 7)
        device::__ko_deriv42_y<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                    in + b * BLK_SZ, blk + b);
    if constexpr (which == 8)
        device::__ko_deriv42_z<PW, PENCILS, PEN_SZ>(out + b * BLK_SZ,
                                                    in + b * BLK_SZ, blk + b);
}

// the same function called twice on different fields, sharing its tile
template <int which>
__global__ void pair(DEVICE_REAL* out1, const DEVICE_REAL* in1,
                     DEVICE_REAL* out2, const DEVICE_REAL* in2,
                     const BlockGPU3D* blk) {
    const int b = blockIdx.z;
    if constexpr (which == 0) {
        device::__deriv644_x<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                  in1 + b * BLK_SZ, blk + b);
        device::__deriv644_x<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                  in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 1) {
        device::__deriv644_y<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                  in1 + b * BLK_SZ, blk + b);
        device::__deriv644_y<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                  in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 2) {
        device::__deriv644_z<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                  in1 + b * BLK_SZ, blk + b);
        device::__deriv644_z<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                  in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 3) {
        device::__deriv644_xx<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                   in1 + b * BLK_SZ, blk + b);
        device::__deriv644_xx<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                   in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 4) {
        device::__deriv644_yy<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                   in1 + b * BLK_SZ, blk + b);
        device::__deriv644_yy<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                   in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 5) {
        device::__deriv644_zz<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                   in1 + b * BLK_SZ, blk + b);
        device::__deriv644_zz<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                   in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 6) {
        device::__ko_deriv42_x<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                    in1 + b * BLK_SZ, blk + b);
        device::__ko_deriv42_x<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                    in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 7) {
        device::__ko_deriv42_y<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                    in1 + b * BLK_SZ, blk + b);
        device::__ko_deriv42_y<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                    in2 + b * BLK_SZ, blk + b);
    }
    if constexpr (which == 8) {
        device::__ko_deriv42_z<PW, PENCILS, PEN_SZ>(out1 + b * BLK_SZ,
                                                    in1 + b * BLK_SZ, blk + b);
        device::__ko_deriv42_z<PW, PENCILS, PEN_SZ>(out2 + b * BLK_SZ,
                                                    in2 + b * BLK_SZ, blk + b);
    }
}

const char* const NAMES[9] = {"deriv644_x",   "deriv644_y",   "deriv644_z",
                              "deriv644_xx",  "deriv644_yy",  "deriv644_zz",
                              "ko_deriv42_x", "ko_deriv42_y", "ko_deriv42_z"};

// grid and block shapes of launch_dir_{x,y,z} in the solvers
void shape(int which, int nb, dim3& grid, dim3& block) {
    const int dir = (which < 6) ? which % 3 : which - 6;
    if (dir == 0) {
        grid  = dim3(N / PENCILS, N, nb);
        block = dim3(N, PENCILS, 1);
    } else {
        grid  = dim3(N / PENCILS, N, nb);
        block = dim3(PENCILS, N, 1);
    }
}

template <int which>
unsigned long long run(int nb, int reps, DEVICE_REAL* d_u1, DEVICE_REAL* d_u2,
                       DEVICE_REAL* d_o1, DEVICE_REAL* d_o2,
                       const BlockGPU3D* d_blk) {
    const size_t n = size_t(nb) * BLK_SZ;
    dim3 grid, block;
    shape(which, nb, grid, block);
    std::vector<DEVICE_REAL> r1(n), r2(n), p1(n), p2(n);

    single<which><<<grid, block>>>(d_o1, d_u1, d_blk);
    single<which><<<grid, block>>>(d_o2, d_u2, d_blk);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(r1.data(), d_o1, n * sizeof(DEVICE_REAL),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(r2.data(), d_o2, n * sizeof(DEVICE_REAL),
                       cudaMemcpyDeviceToHost));

    unsigned long long flips = 0;
    for (int rep = 0; rep < reps; rep++) {
        pair<which><<<grid, block>>>(d_o1, d_u1, d_o2, d_u2, d_blk);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(p1.data(), d_o1, n * sizeof(DEVICE_REAL),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(p2.data(), d_o2, n * sizeof(DEVICE_REAL),
                           cudaMemcpyDeviceToHost));
        // interior points only: the padding columns are computed from
        // never-loaded tile entries and differ between any two launches
        for (int b = 0; b < nb; b++)
            for (int k = PW; k < N - PW; k++)
                for (int j = PW; j < N - PW; j++)
                    for (int i = PW; i < N - PW; i++) {
                        const size_t q =
                            size_t(b) * BLK_SZ + k * N * N + j * N + i;
                        flips += (std::memcmp(&p1[q], &r1[q],
                                              sizeof(DEVICE_REAL)) != 0) +
                                 (std::memcmp(&p2[q], &r2[q],
                                              sizeof(DEVICE_REAL)) != 0);
                    }
    }
    std::printf("  %-13s pair vs single flips=%llu  %s\n", NAMES[which], flips,
                flips ? "FAIL" : "ok");
    return flips;
}

}  // namespace

int main(int argc, char** argv) {
    const int nb   = (argc > 1) ? std::atoi(argv[1]) : 2048;
    const int reps = (argc > 2) ? std::atoi(argv[2]) : 10;

    int n_dev      = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device available\n");
        return 77;  // ctest SKIP_RETURN_CODE
    }

    // half the blocks interior, half with all six faces on the boundary, so
    // the one-sided stencils (and their inner barriers) run too
    std::vector<BlockGPU3D> blk(nb);
    for (int b = 0; b < nb; b++) {
        for (int d = 0; d < 3; d++) {
            blk[b].m_sz[d]         = N;
            blk[b].m_aligned_sz[d] = N;
            blk[b].m_dx[d]         = 0.1 + 0.01 * d;
        }
        blk[b].m_bflag = (b % 2) ? 0x3Fu : 0u;
    }

    const size_t n = size_t(nb) * BLK_SZ;
    std::vector<DEVICE_REAL> u1(n), u2(n);
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<DEVICE_REAL> dist(-1.0, 1.0);
    for (size_t i = 0; i < n; i++) {
        u1[i] = dist(rng);
        u2[i] = dist(rng);
    }

    DEVICE_REAL *d_u1, *d_u2, *d_o1, *d_o2;
    BlockGPU3D* d_blk;
    CUDA_OK(cudaMalloc(&d_u1, n * sizeof(DEVICE_REAL)));
    CUDA_OK(cudaMalloc(&d_u2, n * sizeof(DEVICE_REAL)));
    CUDA_OK(cudaMalloc(&d_o1, n * sizeof(DEVICE_REAL)));
    CUDA_OK(cudaMalloc(&d_o2, n * sizeof(DEVICE_REAL)));
    CUDA_OK(cudaMalloc(&d_blk, nb * sizeof(BlockGPU3D)));
    CUDA_OK(cudaMemcpy(d_u1, u1.data(), n * sizeof(DEVICE_REAL),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u2, u2.data(), n * sizeof(DEVICE_REAL),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_blk, blk.data(), nb * sizeof(BlockGPU3D),
                       cudaMemcpyHostToDevice));

    std::printf("testDerivsBackToBack: %d blocks of %d^3, %d repeats\n", nb, N,
                reps);
    unsigned long long bad = 0;
    bad += run<0>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<1>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<2>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<3>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<4>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<5>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<6>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<7>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);
    bad += run<8>(nb, reps, d_u1, d_u2, d_o1, d_o2, d_blk);

    cudaFree(d_u1);
    cudaFree(d_u2);
    cudaFree(d_o1);
    cudaFree(d_o2);
    cudaFree(d_blk);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
