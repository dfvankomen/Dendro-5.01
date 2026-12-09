// Regression test for TPRestore: a missing or truncated <prefix>_tpid_sol.bin
// must abort with a message naming the file, and a complete file must restore
// exactly. Before the fix the first two returned with F == NULL.
// Usage: testTPRestoreAbort missing|truncated|valid <prefix>
// Exit 0 means TPRestore returned; the driver script expects non-zero for the
// first two modes.
#include <cstdio>
#include <cstring>
#include <string>

#include "TwoPunctures.h"

namespace TPID {
std::string FILE_PREFIX;
double par_b, par_m_plus, par_m_minus, par_q_plus, par_q_minus;
double par_p_plus, par_p_minus, par_alpha0;
double target_M_plus, target_M_minus;
double par_P_plus[3], par_P_minus[3], par_S_plus[3], par_S_minus[3];
double center_offset[3];
unsigned int give_bare_mass, grid_setup_method, verbose;
int initial_lapse;
double adm_tol, Newton_tol, initial_lapse_psi_exponent;
bool replace_lapse_with_sqrt_chi, use_Dilaton, use_Interpolated_solution;
unsigned int npoints_A, npoints_B, npoints_phi;
}  // namespace TPID

static const int NTOTAL   = 4;
static const int N_ARRAYS = 30;  // u, v, cf_v: ten derivative arrays each

// Writes the header, F (NTOTAL - 1 values) and n_arrays full arrays; array k
// holds the value k + 1 + 0.25 * i at index i.
static void write_bin(const std::string &fName, int n_arrays) {
    FILE *fp = fopen(fName.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "test setup: cannot write %s\n", fName.c_str());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    fwrite(&NTOTAL, sizeof(int), 1, fp);
    for (int i = 0; i < NTOTAL - 1; ++i) {
        double f = -1.0 - i;
        fwrite(&f, sizeof(double), 1, fp);
    }
    for (int k = 0; k < n_arrays; ++k)
        for (int i = 0; i < NTOTAL; ++i) {
            double x = k + 1 + 0.25 * i;
            fwrite(&x, sizeof(double), 1, fp);
        }
    fclose(fp);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    if (argc != 3) {
        fprintf(stderr, "usage: %s missing|truncated|valid prefix\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    const std::string mode = argv[1], prefix = argv[2];
    const std::string fName = prefix + "_tpid_sol.bin";
    if (mode == "truncated") write_bin(fName, N_ARRAYS - 1);
    if (mode == "valid") write_bin(fName, N_ARRAYS);

    CCTK_REAL *F = NULL;
    derivs u, v, cf_v;
    TPRestore(F, u, v, cf_v, prefix.c_str(), false);

    if (mode != "valid") {
        printf("RETURNED_WITHOUT_ABORT F=%p\n", (void *)F);
        MPI_Finalize();
        return 0;
    }
    int bad = 0;
    for (int i = 0; i < NTOTAL - 1; ++i) bad += (F[i] != -1.0 - i);
    double *const arrays[N_ARRAYS] = {
        u.d0,    u.d1,    u.d2,    u.d3,    u.d11,    u.d12,    u.d13,
        u.d22,   u.d23,   u.d33,   v.d0,    v.d1,     v.d2,     v.d3,
        v.d11,   v.d12,   v.d13,   v.d22,   v.d23,    v.d33,    cf_v.d0,
        cf_v.d1, cf_v.d2, cf_v.d3, cf_v.d11, cf_v.d12, cf_v.d13, cf_v.d22,
        cf_v.d23, cf_v.d33};
    for (int k = 0; k < N_ARRAYS; ++k)
        for (int i = 0; i < NTOTAL; ++i)
            bad += (arrays[k][i] != k + 1 + 0.25 * i);
    printf("valid restore: %d mismatches\n", bad);
    MPI_Finalize();
    return bad != 0;
}
