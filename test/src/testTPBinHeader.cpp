// Regression test for the parameter header of <prefix>_tpid_sol.bin: TPRestore
// must abort when the file was solved for other parameters or its header is
// damaged, warn on (or with require_bin_header refuse) a headerless file, and
// restore both forms of one solve to the same bytes. Oracle: the parameters
// set here and the header byte offsets. Usage: testTPBinHeader <mode> <prefix>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "TwoPunctures.h"

static const long HEADER_BYTES = 248;
static const int N_ARRAYS      = 30;  // u, v, cf_v: ten derivative arrays each

// The same parameters as Dendro-GR's testTPBinHeader, so a file written by
// either test is read by the other.
static void set_params(unsigned int give_bare_mass = 1) {
    TPID::par_b             = 3.0;
    TPID::par_m_plus        = 0.48;
    TPID::par_m_minus       = 0.48;
    TPID::target_M_plus     = 0.5;
    TPID::target_M_minus    = 0.5;
    for (int i = 0; i < 3; ++i) {
        TPID::par_P_plus[i]  = 0.0;
        TPID::par_P_minus[i] = 0.0;
        TPID::par_S_plus[i]  = 0.0;
        TPID::par_S_minus[i] = 0.0;
    }
    TPID::par_P_plus[1]     = 0.11;
    TPID::par_P_minus[1]    = -0.11;
    TPID::give_bare_mass    = give_bare_mass;
    TPID::initial_lapse     = 2;
    TPID::initial_lapse_psi_exponent = -2.0;
    TPID::grid_setup_method = EVALUATION;
    TPID::Newton_tol        = 1e-10;
    TPID::adm_tol           = 1e-10;
    TPID::npoints_A         = 8;
    TPID::npoints_B         = 8;
    TPID::npoints_phi       = 4;
}

static std::string bin_name(const std::string &prefix) {
    return prefix + "_tpid_sol.bin";
}

static std::vector<char> read_file(const std::string &name) {
    std::vector<char> bytes;
    FILE *fp = fopen(name.c_str(), "rb");
    if (!fp) return bytes;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        bytes.insert(bytes.end(), buf, buf + n);
    fclose(fp);
    return bytes;
}

static void write_file(const std::string &name, const char *data, size_t n) {
    FILE *fp = fopen(name.c_str(), "wb");
    if (!fp || fwrite(data, 1, n, fp) != n) {
        fprintf(stderr, "test setup: cannot write %s\n", name.c_str());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    fclose(fp);
}

// Solves with set_params() and writes <prefix>_tpid_sol.bin, then resets the
// parameters as a fresh evolution run would read them. Returns the bare
// masses the solve used.
struct Masses {
    double plus, minus;
};
static Masses solve(const std::string &prefix,
                    unsigned int give_bare_mass = 1) {
    set_params(give_bare_mass);
    double mp, mm, mp_adm, mm_adm, E, J1, J2, J3;
    TPStore(&mp, &mm, &mp_adm, &mm_adm, &E, &J1, &J2, &J3, prefix.c_str());
    set_params(give_bare_mass);
    return {mp, mm};
}

// Rewrites the file as a headerless one: the layout before the header existed.
static void strip_header(const std::string &from, const std::string &to) {
    const std::vector<char> bytes = read_file(from);
    if ((long)bytes.size() <= HEADER_BYTES) {
        fprintf(stderr, "test setup: %s has no header to strip\n",
                from.c_str());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    write_file(to, bytes.data() + HEADER_BYTES, bytes.size() - HEADER_BYTES);
}

// Overwrites par_b (offset 40) in the header of <prefix>_tpid_sol.bin.
static void set_file_par_b(const std::string &prefix, double par_b) {
    std::vector<char> b = read_file(bin_name(prefix));
    memcpy(b.data() + 40, &par_b, sizeof(par_b));
    write_file(bin_name(prefix), b.data(), b.size());
}

template <typename T>
static T at(const std::vector<char> &bytes, long offset) {
    T x;
    memcpy(&x, bytes.data() + offset, sizeof(T));
    return x;
}

// Checks the header fields at their documented byte offsets.
static int check_layout(const std::string &name) {
    const std::vector<char> b = read_file(name);
    if ((long)b.size() < HEADER_BYTES + 4) {
        printf("layout: %s is %zu bytes\n", name.c_str(), b.size());
        return 1;
    }
    int bad = 0;
    bad += at<int32_t>(b, 0) != -1;
    bad += memcmp(b.data() + 4, "TPIDHDR", 8) != 0;
    bad += at<int32_t>(b, 12) != 1;    // version
    bad += at<int32_t>(b, 16) != 8;    // npoints_A
    bad += at<int32_t>(b, 20) != 8;    // npoints_B
    bad += at<int32_t>(b, 24) != 4;    // npoints_phi
    bad += at<int32_t>(b, 28) != 1;    // give_bare_mass
    bad += at<double>(b, 40) != 3.0;   // par_b
    bad += at<double>(b, 48) != 0.48;  // par_m_plus
    bad += at<double>(b, 64) != 0.5;   // target_M_plus
    bad += at<double>(b, 88) != 1e-10; // Newton_tol
    bad += at<double>(b, 104) != 0.11; // par_P_plus[1]
    bad += at<double>(b, 128) != -0.11;  // par_P_minus[1]
    bad += at<double>(b, 240) != 0.48;   // solved_m_minus
    bad += at<int32_t>(b, HEADER_BYTES) != 8 * 8 * 4;  // ntotal
    printf("layout: %d mismatches\n", bad);
    return bad;
}

struct Restored {
    CCTK_REAL *F = NULL;
    derivs u, v, cf_v;
};

static Restored restore(const std::string &prefix) {
    Restored r;
    TPRestore(r.F, r.u, r.v, r.cf_v, prefix.c_str(), false);
    return r;
}

static std::vector<double *> arrays(const Restored &r) {
    const derivs *d[3] = {&r.u, &r.v, &r.cf_v};
    std::vector<double *> a;
    for (const derivs *x : d) {
        double *const p[10] = {x->d0,  x->d1,  x->d2,  x->d3,  x->d11,
                               x->d12, x->d13, x->d22, x->d23, x->d33};
        a.insert(a.end(), p, p + 10);
    }
    return a;
}

// Restores the headed file and a headerless copy; every array must match
// byte for byte.
static int compare_old_new(const std::string &prefix) {
    const std::string old_prefix = prefix + "_old";
    strip_header(bin_name(prefix), bin_name(old_prefix));
    const Restored a = restore(prefix);
    const Restored b = restore(old_prefix);
    const int ntotal = TPID::npoints_A * TPID::npoints_B * TPID::npoints_phi;
    int bad = memcmp(a.F, b.F, sizeof(double) * (ntotal - 1)) != 0;
    const std::vector<double *> x = arrays(a), y = arrays(b);
    for (int k = 0; k < N_ARRAYS; ++k)
        bad += memcmp(x[k], y[k], sizeof(double) * ntotal) != 0;
    printf("old and new restore: %d differing arrays\n", bad);
    return bad;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    TP_OMP_THREADS = 1;
    if (argc != 3) {
        fprintf(stderr, "usage: %s mode prefix\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    const std::string mode = argv[1], prefix = argv[2];
    int rc = 0;

    if (mode == "write") {  // solve only, for the cross-repository check
        solve(prefix);
    } else if (mode == "read") {  // restore a file written elsewhere
        set_params();
        restore(prefix);
        printf("RESTORED\n");
    } else if (mode == "match") {
        solve(prefix);
        rc = check_layout(bin_name(prefix));
        restore(prefix);
        printf("RESTORED\n");
    } else if (mode == "roundoff") {  // within the comparison tolerance
        solve(prefix);
        TPID::par_b = std::nextafter(TPID::par_b, 4.0);
        restore(prefix);
        printf("RESTORED\n");
    } else if (mode == "identical") {
        solve(prefix);
        rc = compare_old_new(prefix);
    } else if (mode == "headerless" || mode == "headerless_refused") {
        solve(prefix + "_headed");
        strip_header(bin_name(prefix + "_headed"), bin_name(prefix));
        TPID::require_bin_header = (mode == "headerless_refused");
        restore(prefix);
        printf("HEADERLESS_RESTORED\n");
    } else if (mode == "bare_mass_search") {
        // a run that evaluates with the solved masses restores
        const Masses solved = solve(prefix, 0);
        const std::vector<char> b = read_file(bin_name(prefix));
        rc = (long)b.size() < HEADER_BYTES || solved.plus == 0.48 ||
             solved.minus == 0.48 ||
             at<double>(b, 48) != 0.48 ||          // par_m_plus
             at<double>(b, 232) != solved.plus ||  // solved_m_plus
             at<double>(b, 240) != solved.minus;   // solved_m_minus
        printf("bare mass search: %d mismatches\n", rc);
        TPID::par_m_plus  = solved.plus;
        TPID::par_m_minus = solved.minus;
        restore(prefix);
        printf("RESTORED\n");
    } else if (mode == "bare_mass_unsolved" ||
               mode == "bare_mass_unsolved_minus") {
        // the run would evaluate with the first guess 0.48 for m_plus (or only
        // for m_minus), not with the solved masses; bare_mass_search shows the
        // solve moves them off 0.48
        const Masses solved = solve(prefix, 0);
        if (mode == "bare_mass_unsolved_minus") TPID::par_m_plus = solved.plus;
        restore(prefix);
        printf("RETURNED_WITHOUT_ABORT\n");
    } else if (mode == "bare_mass_targets") {
        // BSSN's par reader sets par_m to the ADM targets, so a give_bare_mass
        // 0 file never restores there
        solve(prefix, 0);
        TPID::par_m_plus  = TPID::target_M_plus;
        TPID::par_m_minus = TPID::target_M_minus;
        restore(prefix);
        printf("RETURNED_WITHOUT_ABORT\n");
    } else if (mode == "target_ignored") {
        // with give_bare_mass 1 the ADM targets and adm_tol are not compared
        solve(prefix);
        TPID::target_M_plus = 0.55;
        TPID::adm_tol       = 1e-6;
        restore(prefix);
        printf("RESTORED\n");
    } else if (mode == "tolerance" || mode == "truncated_header" ||
               mode == "truncated_body" || mode == "bad_magic") {
        solve(prefix);
        if (mode == "tolerance") {
            TPID::par_b *= 1.0 + 1e-12;  // 100 times the comparison tolerance
        } else {
            std::vector<char> b = read_file(bin_name(prefix));
            if (mode == "bad_magic")
                b[4] = 'X';
            else if (mode == "truncated_body")
                b.resize(HEADER_BYTES + 4 + 100 * sizeof(double));
            else
                b.resize(100);
            write_file(bin_name(prefix), b.data(), b.size());
        }
        restore(prefix);
        printf("RETURNED_WITHOUT_ABORT\n");
    } else if (mode == "version") {
        solve(prefix);
        std::vector<char> b = read_file(bin_name(prefix));
        const int32_t v2 = 2;
        memcpy(b.data() + 12, &v2, sizeof(v2));
        write_file(bin_name(prefix), b.data(), b.size());
        restore(prefix);
        printf("RETURNED_WITHOUT_ABORT\n");
    } else if (mode == "nan_in_file") {
        solve(prefix);
        set_file_par_b(prefix, NAN);
        restore(prefix);
        printf("RETURNED_WITHOUT_ABORT\n");
    } else if (mode == "tolerance_larger") {
        // 68 ulp apart: within 1e-14 of the file's par_b, not of the run's
        solve(prefix);
        set_file_par_b(prefix, 3.0198066269804409);
        TPID::par_b = 3.0198066269804107;
        restore(prefix);
        printf("RESTORED\n");
    } else {
        // One parameter differs between the solve and the restore.
        solve(prefix, mode == "target_mass" ? 0 : 1);
        if (mode == "mass") {
            TPID::par_m_plus = 0.6;
        } else if (mode == "target_mass") {
            TPID::target_M_plus = 0.55;
        } else if (mode == "momentum") {
            TPID::par_P_plus[1] = 0.2;
        } else if (mode == "tolerance_edge") {
            TPID::par_P_plus[1] *= 1.0 + 2e-14;  // twice the tolerance
        } else if (mode == "nan_in_parameters") {
            TPID::par_b = NAN;
        } else if (mode == "separation") {
            TPID::par_b = 4.0;
        } else if (mode == "resolution") {
            TPID::npoints_A = 10;
        } else {
            fprintf(stderr, "unknown mode %s\n", mode.c_str());
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
        restore(prefix);
        printf("RETURNED_WITHOUT_ABORT\n");
    }
    MPI_Finalize();
    return rc;
}
