// The GPU pencil stencils set every point inside the padding, differentiate a
// polynomial at the wall rows too, and read nothing outside a wall. Oracles: NaN
// prefilled outputs, NaN outside the walls, polynomial derivatives.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "derivs_cu.cuh"

#ifndef TEST_PADDING
#define TEST_PADDING 3
#endif

static int checked = 0, failed = 0;

// Largest error of the first derivative, the second and the dissipation along
// one axis, on a one-element block; wall is -1 (none), 0 (low side), 1 (high).
template <int pw>
static double worstError(int axis, int wall) {
    constexpr int n = 4 * pw + 1, N = n * n * n;
    constexpr unsigned int WALL[3][2] = {{OCT_DIR_LEFT, OCT_DIR_RIGHT},
                                         {OCT_DIR_DOWN, OCT_DIR_UP},
                                         {OCT_DIR_BACK, OCT_DIR_FRONT}};
    const double h = 0.1, nan = std::numeric_limits<double>::quiet_NaN();
    BlockGPU3D blk;
    for (int d = 0; d < 3; d++) {
        blk.m_dx[d] = h;
        blk.m_sz[d] = blk.m_aligned_sz[d] = n;
    }
    if (wall >= 0) blk.m_bflag = 1u << WALL[axis][wall];

    const int stride[3] = {1, n, n * n};
    std::vector<double> p4(N), p2(N), out[3];
    for (int pp = 0; pp < N; pp++) {
        const int i        = pp / stride[axis] % n;
        const double s     = i * h;
        const bool outside = (wall == 0 && i < pw) || (wall == 1 && i >= n - pw);
        p4[pp] = outside ? nan : 1 + s * (1 + s * (1 + s * (1 + s)));
        p2[pp] = outside ? nan : 1 + s * (1 + s);
    }

    double *d_u, *d_out;
    BlockGPU3D* d_blk;
    cudaMalloc(&d_u, N * sizeof(double));
    cudaMalloc(&d_out, N * sizeof(double));
    cudaMalloc(&d_blk, sizeof blk);
    cudaMemcpy(d_blk, &blk, sizeof blk, cudaMemcpyHostToDevice);
    // the launch shapes of the solvers: whole pencils along the axis
    const dim3 grid(1, n), team(n, n);
    for (int op = 0; op < 3; op++) {
        out[op].assign(N, nan);
        cudaMemcpy(d_u, op == 2 ? p2.data() : p4.data(), N * sizeof(double),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_out, out[op].data(), N * sizeof(double),
                   cudaMemcpyHostToDevice);
        using namespace device;
        switch (3 * op + axis) {
            case 0: gpu_deriv_x<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 1: gpu_deriv_y<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 2: gpu_deriv_z<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 3: gpu_deriv_xx<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 4: gpu_deriv_yy<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 5: gpu_deriv_zz<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 6: gpu_ko_deriv_x<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 7: gpu_ko_deriv_y<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
            case 8: gpu_ko_deriv_z<pw, n, n><<<grid, team>>>(d_out, d_u, d_blk); break;
        }
        cudaMemcpy(out[op].data(), d_out, N * sizeof(double),
                   cudaMemcpyDeviceToHost);
    }
    const cudaError_t rc = cudaGetLastError();
    cudaFree(d_u);
    cudaFree(d_out);
    cudaFree(d_blk);
    if (rc != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(rc));
        return nan;
    }

    double worst = 0.0;
    for (int k = pw; k < n - pw; k++)
        for (int j = pw; j < n - pw; j++)
            for (int i = pw; i < n - pw; i++) {
                const int pp   = i + n * (j + n * k);
                const double s = (pp / stride[axis] % n) * h;
                for (double err : {out[0][pp] - (1 + s * (2 + s * (3 + 4 * s))),
                                   out[1][pp] - (2 + s * (6 + 12 * s)),
                                   out[2][pp]}) {
                    if (std::isnan(err)) return nan;
                    worst = std::fmax(worst, std::fabs(err));
                }
            }
    return worst;
}

template <int pw>
static void checkPadding() {
    for (int axis = 0; axis < 3; axis++)
        for (int wall = -1; wall < 2; wall++) {
            const double err = worstError<pw>(axis, wall);
            const bool ok    = err < 1e-10;  // absolute, measured 1e-12; false for NaN
            checked++;
            failed += !ok;
            std::printf("%s padding %d, axis %c, wall %s: %.1e\n",
                        ok ? "ok  " : "FAIL", pw, "xyz"[axis],
                        wall < 0 ? "none" : wall ? "high" : "low", err);
        }
}

int main() {
    checkPadding<TEST_PADDING>();
    if (TEST_PADDING == 3) checkPadding<4>();
    std::printf("testLegacyDerivsGPU: %d checked, %d failed -> %s\n", checked,
                failed, failed ? "FAIL" : "PASS");
    return failed != 0;
}
