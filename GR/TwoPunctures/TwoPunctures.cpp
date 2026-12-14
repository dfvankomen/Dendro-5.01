/* TwoPunctures:  File  "TwoPunctures.c"*/

#include "TwoPunctures.h"

#include <assert.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cmath>
#include <iostream>

#include "grUtils.h"
#include "parameters.h"

namespace TPID {
PunctureVarsWriter g_vars_writer = nullptr;
void registerPunctureVarsWriter(PunctureVarsWriter w) { g_vars_writer = w; }
// Refuse a solver data file without the parameter header instead of warning.
// Owner: David. Remove when refusing such files becomes the default.
bool require_bin_header = false;
}  // namespace TPID

static
void write_coefficient_file(FILE* file, derivs w, int num_tot){
  /* Write w to file */

  /* We assume that the first two lines have already been written */
  /* The first line contains n1, n2, n3, the second mp, mm */
  /* Opening and closing file is up to the caller */
  for (int j = 0; j < num_tot; ++j)
    fprintf(file, "%.16e %.16e %.16e %.16e\n",
            (double)w.d0[j], (double)w.d1[j],
            (double)w.d2[j], (double)w.d3[j]);
}


static
void load_coefficient_file(FILE* file, derivs w, int num_tot){
  /* Load content of file into w */
  /* file has to be like the matrix w */

  /* We assume that the first two lines have already been read */
  /* The first line contains n1, n2, n3, the second mp, mm */
  /* Opening and closing file is up to the caller */
  for (int j = 0; j < num_tot; ++j)
    fscanf(file, "%le %le %le %le\n",
           &(w.d0[j]), &(w.d1[j]), &(w.d2[j]), &(w.d3[j]));
}

/* Swap two variables */
static inline
void swap(CCTK_REAL* a, CCTK_REAL* b)
{
    CCTK_REAL t = *a;
    *a = *b;
    *b = t;
}

// inline double EXTEND(double M, double r) {
//     return (M * (3. / 8 * pow(r, 4) / pow(TPID::TCP_Extend_Radius, 5) -
//                  5. / 4 * pow(r, 2) / pow(TPID::TCP_Extend_Radius, 3) +
//                  15. / 8 / TPID::TCP_Extend_Radius));
// }

#undef SWAP
#define SWAP(a,b) (swap(&(a),&(b)))



/* -------------------------------------------------------------------*/
void TwoPunctures(const double xx1, const double yy1, const double zz1,
                  double *vars, double *mp, double *mm, double *mp_adm,
                  double *mm_adm, double *E, double *J1, double *J2,
                  double *J3) {
    *mp = TPID::par_m_plus;
    *mm = TPID::par_m_minus;

    enum GRID_SETUP_METHOD { GSM_Taylor_expansion, GSM_evaluation };
    enum GRID_SETUP_METHOD gsm;

    int rank, npes;
    MPI_Comm_size(TP_MPI_COMM, &npes);
    MPI_Comm_rank(TP_MPI_COMM, &rank);

    int antisymmetric_lapse, averaged_lapse, pmn_lapse, brownsville_lapse;

    int const nvar = 1, n1 = TPID::npoints_A, n2 = TPID::npoints_B,
              n3 = TPID::npoints_phi;

    int const ntotal = n1 * n2 * n3 * nvar;

#if 1
    int percent10 = 0;
#endif
    static CCTK_REAL *F = NULL;
    static derivs u, v, cf_v;
    CCTK_REAL admMass;

    // lazy load fires from rank 0 inside function2Octree's serial phase --
    // no collectives, or we deadlock against the other ranks' MPI_Bcast.
    if (!F)
        TPRestore(F, u, v, cf_v, TPID::FILE_PREFIX.c_str(),
                  /*mpi_bcast=*/false);

    if (TPID::grid_setup_method == TAYLOR_EXPANSION) {
        gsm = GSM_Taylor_expansion;
    } else if (TPID::grid_setup_method == EVALUATION) {
        gsm = GSM_evaluation;
    } else {
        if (!rank)
            printf("internal error. unknown grid_setup_method = %d\n",
                   TPID::grid_setup_method);

        exit(-1);
    }

    antisymmetric_lapse = (TPID::initial_lapse == LAPSE_ANTISYMMETRIC) ? 1 : 0;
    averaged_lapse = (TPID::initial_lapse == LAPSE_AVERAGED) ? 1 : 0;
    pmn_lapse = (TPID::initial_lapse == LAPSE_PSIN) ? 1 : 0;
    if (pmn_lapse) {
        /*if(!rank)
          printf("Setting initial lapse to psi ^ %f profile.\n",
          TPID::initial_lapse_psi_exponent);*/
    }

    brownsville_lapse = (TPID::initial_lapse == LAPSE_BROWNSVILLE) ? 1 : 0;

    if (brownsville_lapse) {
        /*if(!rank)
         printf( "Setting initial lapse to a Brownsville-style profile with exp
         %f.", TPID::initial_lapse_psi_exponent);*/
    }

    /*if(!rank)
      printf("Interpolating result.\n");*/

    /* Apparently in Cactus, you can choose to save one of the following
     * to 3D arrays:
     *    psi
     *    psi + first derivatives
     *    psi + first derivatives + second derivatives.
     *
     * For now I only provide the option to save psi.
     */

    int metric_type = MT_STANDARD;
    int conformal_storage = CS_FACTOR;
    int conformal_state;

    if (metric_type == MT_STATIC_CONFORMAL) {
        if (conformal_storage == CS_FACTOR) {
            conformal_state = 1;
        } else if (conformal_storage == CS_FACTOR_DERIVS) {
            conformal_state = 2;
        } else if (conformal_storage == CS_FACTOR_SECOND_DERIVS) {
            conformal_state = 3;
        }
    } else {
        conformal_state = 0;
    }

    CCTK_REAL xx, yy, zz;
    const double x = xx1;
    const double y = yy1;
    const double z = zz1;

    xx = x - TPID::center_offset[0];
    yy = y - TPID::center_offset[1];
    zz = z - TPID::center_offset[2];

    CCTK_REAL r_plus = sqrt(pow(xx - TPID::par_b, 2) + pow(yy, 2) + pow(zz, 2));
    CCTK_REAL r_minus =
        sqrt(pow(xx + TPID::par_b, 2) + pow(yy, 2) + pow(zz, 2));

    CCTK_REAL U;
    switch (gsm) {
        case GSM_Taylor_expansion:
            U = TCP_PunctTaylorExpandAtArbitPosition(0, nvar, n1, n2, n3, v, xx, yy,
                                                 zz);
            break;
        case GSM_evaluation:
            U = TCP_PunctIntPolAtArbitPositionFast(0, nvar, n1, n2, n3, cf_v, xx,
                                               yy, zz);
            break;
        default:
            assert(0);
    }
            r_plus = pow (pow (r_plus, 4) + pow (TPID::TCP_epsilon, 4), 0.25);
        r_minus = pow (pow (r_minus, 4) + pow (TPID::TCP_epsilon, 4), 0.25);
        if (r_plus < TPID::TCP_Tiny)
            r_plus = TPID::TCP_Tiny;
        if (r_minus < TPID::TCP_Tiny)
            r_minus = TPID::TCP_Tiny;
        CCTK_REAL psi1 = sqrt(
          (1. + U + 0.5 * *mp / r_plus + 0.5 * *mm / r_minus) *
          (1. + U + 0.5 * *mp / r_plus + 0.5 * *mm / r_minus) -
          0.25 * (
            (TPID::par_q_plus / r_plus + TPID::par_q_minus / r_minus) *
            (TPID::par_q_plus / r_plus + TPID::par_q_minus / r_minus)
          )
        );
        if (r_plus < TPID::TCP_Extend_Radius) {
          psi1 = sqrt(
            (1. + U + 0.5 * EXTEND(*mp, r_plus) + 0.5 * *mm / r_minus) *
            (1. + U + 0.5 * EXTEND(*mp, r_plus) + 0.5 * *mm / r_minus) -
            0.25 * (
              (EXTEND(TPID::par_q_plus, r_plus) + TPID::par_q_minus / r_minus) *
              (EXTEND(TPID::par_q_plus, r_plus) + TPID::par_q_minus / r_minus)
            )
          );
        }
        if (r_minus < TPID::TCP_Extend_Radius) {
          psi1 = sqrt(
            (1. + U + 0.5 * EXTEND(*mm, r_minus) + 0.5 * *mp / r_plus) *
            (1. + U + 0.5 * EXTEND(*mm, r_minus) + 0.5 * *mp / r_plus) -
            0.25 * (
              (EXTEND(TPID::par_q_minus, r_minus) + TPID::par_q_plus / r_plus) *
              (EXTEND(TPID::par_q_minus, r_minus) + TPID::par_q_plus / r_plus)
            )
          );

        }

        CCTK_REAL psi6 = psi1 * psi1 * psi1 * psi1 * psi1 * psi1;

    CCTK_REAL static_psi = 1;

    CCTK_REAL Aij[3][3];
    TCP_BY_Aijofxyz(xx, yy, zz, Aij);

    double alpha = 1.0;

    if ((conformal_state > 0) || (pmn_lapse) || (brownsville_lapse)) {
        CCTK_REAL xp, yp, zp, rp, ir;
        CCTK_REAL s1, s3, s5;
        CCTK_REAL p, px, py, pz, pxx, pxy, pxz, pyy, pyz, pzz;
        p = 1.0;
        px = py = pz = 0.0;
        pxx = pxy = pxz = 0.0;
        pyy = pyz = pzz = 0.0;

        /* first puncture */
        xp = xx - TPID::par_b;
        yp = yy;
        zp = zz;
        rp = sqrt(xp * xp + yp * yp + zp * zp);
        rp = pow(pow(rp, 4) + pow(TPID::TCP_epsilon, 4), 0.25);
        if (rp < TPID::TCP_Tiny) rp = TPID::TCP_Tiny;

        ir = 1.0 / rp;

        if (rp < TPID::TCP_Extend_Radius) {
            ir = EXTEND(1., rp);
        }

        s1 = 0.5 * *mp * ir;
        s3 = -s1 * ir * ir;
        s5 = -3.0 * s3 * ir * ir;

        p += s1;

        px += xp * s3;
        py += yp * s3;
        pz += zp * s3;

        pxx += xp * xp * s5 + s3;
        pxy += xp * yp * s5;
        pxz += xp * zp * s5;
        pyy += yp * yp * s5 + s3;
        pyz += yp * zp * s5;
        pzz += zp * zp * s5 + s3;

        /* second puncture */
        xp = xx + TPID::par_b;
        yp = yy;
        zp = zz;
        rp = sqrt(xp * xp + yp * yp + zp * zp);
        rp = pow(pow(rp, 4) + pow(TPID::TCP_epsilon, 4), 0.25);
        if (rp < TPID::TCP_Tiny) rp = TPID::TCP_Tiny;
        ir = 1.0 / rp;

        if (rp < TPID::TCP_Extend_Radius) {
            ir = EXTEND(1., rp);
        }

        s1 = 0.5 * *mm * ir;
        s3 = -s1 * ir * ir;
        s5 = -3.0 * s3 * ir * ir;

        p += s1;

        px += xp * s3;
        py += yp * s3;
        pz += zp * s3;

        pxx += xp * xp * s5 + s3;
        pxy += xp * yp * s5;
        pxz += xp * zp * s5;
        pyy += yp * yp * s5 + s3;
        pyz += yp * zp * s5;
        pzz += zp * zp * s5 + s3;

        if (conformal_state >= 1) {
            static_psi = p;
        }
        if (conformal_state >= 2 && !rank) {
            printf("Code doesn't yet work for conformal_state == 2.\n");
        }
        if (conformal_state >= 3 && !rank) {
            printf("Code doesn't yet work for conformal_state == 3.\n");
        }

        if (pmn_lapse)
            alpha = pow(p, TPID::initial_lapse_psi_exponent);
        if (brownsville_lapse)
            alpha = 2.0 / (1.0 + pow(p, TPID::initial_lapse_psi_exponent));

    } /* if conformal-state > 0 */

    if (antisymmetric_lapse || averaged_lapse) {
        alpha = ((1.0 - 0.5 * *mp / r_plus - 0.5 * *mm / r_minus) /
                 (1.0 + 0.5 * *mp / r_plus + 0.5 * *mm / r_minus));

        if (r_plus < TPID::TCP_Extend_Radius) {
            alpha = ((1.0 - 0.5 * EXTEND(*mp, r_plus) - 0.5 * *mm / r_minus) /
                     (1.0 + 0.5 * EXTEND(*mp, r_plus) + 0.5 * *mm / r_minus));
        }
        if (r_minus < TPID::TCP_Extend_Radius) {
            alpha = ((1.0 - 0.5 * EXTEND(*mm, r_minus) - 0.5 * *mp / r_plus) /
                     (1.0 + 0.5 * EXTEND(*mp, r_minus) + 0.5 * *mp / r_plus));
        }

        if (averaged_lapse) {
            alpha = 0.5 * (1.0 + alpha);
        }
    }

    double gd[3][3];
    gd[0][0] = pow(psi1 / static_psi, 4);
    gd[0][1] = 0.0;
    gd[0][2] = 0.0;
    gd[1][0] = 0.0;
    gd[1][1] = pow(psi1 / static_psi, 4);
    gd[1][2] = 0.0;
    gd[2][0] = 0.0;
    gd[2][1] = 0.0;
    gd[2][2] = pow(psi1 / static_psi, 4);

    double Kd[3][3];
    Kd[0][0] = Aij[0][0] / pow(psi1, 2);
    Kd[0][1] = Aij[0][1] / pow(psi1, 2);
    Kd[0][2] = Aij[0][2] / pow(psi1, 2);
    Kd[1][0] = Kd[0][1];
    Kd[1][1] = Aij[1][1] / pow(psi1, 2);
    Kd[1][2] = Aij[1][2] / pow(psi1, 2);
    Kd[2][0] = Kd[0][2];
    Kd[2][1] = Kd[1][2];
    Kd[2][2] = Aij[2][2] / pow(psi1, 2);

    double gu[3][3], gtd[3][3], Atd[3][3];
    double detgd, idetgd, trK;
    double chi;
    double t1, t2, t4, t6, t7, t9, t10, t12, t16;

#include "adm2emda.h"

    if (TPID::replace_lapse_with_sqrt_chi) alpha = pow(chi, 0.5);

    if (TPID::g_vars_writer == nullptr) {
        fprintf(stderr,
                "TPID: no PunctureVarsWriter registered. Call "
                "TPID::registerPunctureVarsWriter(...) in main() before "
                "TwoPunctures() runs.\n");
        abort();
    }
    TPID::g_vars_writer(vars, gtd, Atd, chi, trK, alpha);

    if (0) {
        /* Keep the result around for the next time */
        free_dvector(F, 0, ntotal - 1);
        TCP_free_derivs(&u, ntotal);
        TCP_free_derivs(&v, ntotal);
        TCP_free_derivs(&cf_v, ntotal);
    }
}

// A converging bare mass iteration takes about 10 iterations; 100 only
// trips on a stall.
static const int TP_ADM_MAX_ITER = 100;

// Parameter header of <prefix>_tpid_sol.bin, version 1, 248 bytes in native
// byte order before the solution: int32 -1, char[8] "TPIDHDR", int32 version,
// int32 TPBinInt fields, double TPBinDouble fields. Dendro-GR's BSSN_GR
// TwoPunctures.cpp writes the same layout. A headerless file starts with
// ntotal >= 2. Older readers take the -1 as ntotal: one that checks it
// calls MPI_Abort; one that does not exits through dvector's failed
// allocation (exit(-1), no MPI_Abort).
static const int32_t TP_BIN_MARKER = -1;
static const char TP_BIN_MAGIC[8] = {'T', 'P', 'I', 'D', 'H', 'D', 'R', '\0'};
static const int32_t TP_BIN_VERSION = 1;

enum TPBinInt {
    BI_NPOINTS_A,
    BI_NPOINTS_B,
    BI_NPOINTS_PHI,
    BI_GIVE_BARE_MASS,
    BI_USE_DILATON,
    BI_USE_INTERPOLATED_SOLUTION,
    BI_COUNT
};
static const char *const TP_BIN_INT_NAMES[BI_COUNT] = {
    "npoints_A",      "npoints_B",   "npoints_phi",
    "give_bare_mass", "use_Dilaton", "use_Interpolated_solution"};

// par_m_* are the parameter values (the initial guess when give_bare_mass is
// 0); solved_m_* are the bare masses the final solve used.
enum TPBinDouble {
    BD_PAR_B,
    BD_PAR_M_PLUS,
    BD_PAR_M_MINUS,
    BD_TARGET_M_PLUS,
    BD_TARGET_M_MINUS,
    BD_ADM_TOL,
    BD_NEWTON_TOL,
    BD_PAR_P_PLUS,
    BD_PAR_P_MINUS = BD_PAR_P_PLUS + 3,
    BD_PAR_S_PLUS  = BD_PAR_P_MINUS + 3,
    BD_PAR_S_MINUS = BD_PAR_S_PLUS + 3,
    BD_PAR_Q_PLUS  = BD_PAR_S_MINUS + 3,
    BD_PAR_Q_MINUS,
    BD_PAR_MAGNETIC_P_PLUS,
    BD_PAR_MAGNETIC_P_MINUS,
    BD_PAR_ALPHA0,
    BD_SOLVED_M_PLUS,
    BD_SOLVED_M_MINUS,
    BD_COUNT
};
static const char *const TP_BIN_DOUBLE_NAMES[BD_COUNT] = {
    "par_b",          "par_m_plus",     "par_m_minus",    "target_M_plus",
    "target_M_minus", "adm_tol",        "Newton_tol",     "par_P_plus[0]",
    "par_P_plus[1]",  "par_P_plus[2]",  "par_P_minus[0]", "par_P_minus[1]",
    "par_P_minus[2]", "par_S_plus[0]",  "par_S_plus[1]",  "par_S_plus[2]",
    "par_S_minus[0]", "par_S_minus[1]", "par_S_minus[2]", "par_q_plus",
    "par_q_minus",    "par_p_plus",     "par_p_minus",    "par_alpha0",
    "solved_m_plus",  "solved_m_minus"};

struct TPBinHeader {
    int32_t ints[BI_COUNT];
    double dbls[BD_COUNT];
};

static TPBinHeader TPBinHeaderFromParams(double par_m_plus, double par_m_minus,
                                         double solved_m_plus,
                                         double solved_m_minus) {
    TPBinHeader h;
    h.ints[BI_NPOINTS_A]                 = TPID::npoints_A;
    h.ints[BI_NPOINTS_B]                 = TPID::npoints_B;
    h.ints[BI_NPOINTS_PHI]               = TPID::npoints_phi;
    h.ints[BI_GIVE_BARE_MASS]            = TPID::give_bare_mass;
    h.ints[BI_USE_DILATON]               = TPID::use_Dilaton;
    h.ints[BI_USE_INTERPOLATED_SOLUTION] = TPID::use_Interpolated_solution;

    h.dbls[BD_PAR_B]          = TPID::par_b;
    h.dbls[BD_PAR_M_PLUS]     = par_m_plus;
    h.dbls[BD_PAR_M_MINUS]    = par_m_minus;
    h.dbls[BD_TARGET_M_PLUS]  = TPID::target_M_plus;
    h.dbls[BD_TARGET_M_MINUS] = TPID::target_M_minus;
    h.dbls[BD_ADM_TOL]        = TPID::adm_tol;
    h.dbls[BD_NEWTON_TOL]     = TPID::Newton_tol;
    for (int i = 0; i < 3; ++i) {
        h.dbls[BD_PAR_P_PLUS + i]  = TPID::par_P_plus[i];
        h.dbls[BD_PAR_P_MINUS + i] = TPID::par_P_minus[i];
        h.dbls[BD_PAR_S_PLUS + i]  = TPID::par_S_plus[i];
        h.dbls[BD_PAR_S_MINUS + i] = TPID::par_S_minus[i];
    }
    h.dbls[BD_PAR_Q_PLUS]           = TPID::par_q_plus;
    h.dbls[BD_PAR_Q_MINUS]          = TPID::par_q_minus;
    h.dbls[BD_PAR_MAGNETIC_P_PLUS]  = TPID::par_p_plus;
    h.dbls[BD_PAR_MAGNETIC_P_MINUS] = TPID::par_p_minus;
    h.dbls[BD_PAR_ALPHA0]           = TPID::par_alpha0;
    h.dbls[BD_SOLVED_M_PLUS]        = solved_m_plus;
    h.dbls[BD_SOLVED_M_MINUS]       = solved_m_minus;
    return h;
}

static void TPWriteBinHeader(FILE *fp, const TPBinHeader &h) {
    fwrite(&TP_BIN_MARKER, sizeof(int32_t), 1, fp);
    fwrite(TP_BIN_MAGIC, 1, sizeof(TP_BIN_MAGIC), fp);
    fwrite(&TP_BIN_VERSION, sizeof(int32_t), 1, fp);
    fwrite(h.ints, sizeof(int32_t), BI_COUNT, fp);
    fwrite(h.dbls, sizeof(double), BD_COUNT, fp);
}

// The ADM mass targets and adm_tol enter the solve only when it searches for
// the bare masses; par_m_* then is only the first guess. The solved masses
// are compared with the run's par_m_*, the masses TwoPunctures() evaluates
// with, so a give_bare_mass 0 file restores only into a run whose par_m_* are
// the solved masses.
static bool TPBinDoubleCompared(int field, int give_bare_mass) {
    switch (field) {
        case BD_TARGET_M_PLUS:
        case BD_TARGET_M_MINUS:
        case BD_ADM_TOL:
            return give_bare_mass == 0;
        case BD_PAR_M_PLUS:
        case BD_PAR_M_MINUS:
            return give_bare_mass != 0;
        default:
            return true;
    }
}

// Both sides parse the same decimal text, so equal parameters are bit-equal;
// 1e-14 relative (about 45 ulp) only absorbs a few roundings on the way.
static bool TPBinSameDouble(double a, double b) {
    return fabs(a - b) <= 1e-14 * fmax(fabs(a), fabs(b));
}

static const char TP_BIN_RERUN[] =
    "Rerun the tpid solve with these parameters.";

static void TPBinMismatch(const char *fName, const char *name, double in_file,
                          double in_params, const char *advice) {
    fprintf(stderr,
            "ERROR: TPID solver data '%s' does not match the parameters: %s "
            "is %.16g in the file and %.16g in the parameters. %s\n",
            fName, name, in_file, in_params, advice);
    MPI_Abort(TP_MPI_COMM, 1);
}

// Reads the header after its marker and aborts on the first field that
// differs from the current parameters.
static void TPCheckBinHeader(FILE *fp, const char *fName) {
    char magic[sizeof(TP_BIN_MAGIC)];
    int32_t version;
    if (fread(magic, 1, sizeof(magic), fp) != sizeof(magic) ||
        memcmp(magic, TP_BIN_MAGIC, sizeof(magic)) != 0 ||
        fread(&version, sizeof(int32_t), 1, fp) != 1) {
        fprintf(stderr,
                "ERROR: TPID solver data '%s' has a damaged parameter "
                "header.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }
    if (version != TP_BIN_VERSION) {
        fprintf(stderr,
                "ERROR: TPID solver data '%s' has header version %d; this "
                "build reads version %d.\n",
                fName, version, TP_BIN_VERSION);
        MPI_Abort(TP_MPI_COMM, 1);
    }
    TPBinHeader file;
    if (fread(file.ints, sizeof(int32_t), BI_COUNT, fp) != BI_COUNT ||
        fread(file.dbls, sizeof(double), BD_COUNT, fp) != BD_COUNT) {
        fprintf(stderr,
                "ERROR: TPID solver data '%s' is truncated. Rerun the tpid "
                "solve.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }

    const TPBinHeader par =
        TPBinHeaderFromParams(TPID::par_m_plus, TPID::par_m_minus,
                              TPID::par_m_plus, TPID::par_m_minus);
    char solved_advice[300];
    snprintf(solved_advice, sizeof(solved_advice),
             "TwoPunctures() evaluates with par_m_plus and par_m_minus: set "
             "them to the solved masses, %.17g and %.17g.",
             file.dbls[BD_SOLVED_M_PLUS], file.dbls[BD_SOLVED_M_MINUS]);
    for (int i = 0; i < BI_COUNT; ++i)
        if (file.ints[i] != par.ints[i])
            TPBinMismatch(fName, TP_BIN_INT_NAMES[i], file.ints[i],
                          par.ints[i], TP_BIN_RERUN);
    for (int i = 0; i < BD_COUNT; ++i)
        if (TPBinDoubleCompared(i, par.ints[BI_GIVE_BARE_MASS]) &&
            !TPBinSameDouble(file.dbls[i], par.dbls[i])) {
            const bool solved =
                (i == BD_SOLVED_M_PLUS || i == BD_SOLVED_M_MINUS);
            TPBinMismatch(fName, TP_BIN_DOUBLE_NAMES[i], file.dbls[i],
                          par.dbls[i], solved ? solved_advice : TP_BIN_RERUN);
        }
}

static void TPHeaderlessFile(const char *fName, bool print) {
    if (TPID::require_bin_header) {
        fprintf(stderr,
                "ERROR: TPID solver data '%s' has no parameter header and "
                "require_bin_header is set. Rerun the tpid solve.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }
    if (print)
        fprintf(stderr,
                "WARNING: TPID solver data '%s' has no parameter header, so "
                "nothing checks that it was solved for these parameters. "
                "Rerun the tpid solve, or set require_bin_header to refuse "
                "such files.\n",
                fName);
}

void TPStore(double *mp, double *mm, double *mp_adm, double *mm_adm, double *E,
             double *J1, double *J2, double *J3, const char *fprefix) {
    // the bare mass search overwrites TPID::par_m_*
    const double par_m_plus = TPID::par_m_plus, par_m_minus = TPID::par_m_minus;
    *mp = TPID::par_m_plus;
    *mm = TPID::par_m_minus;
    enum GRID_SETUP_METHOD { GSM_Taylor_expansion, GSM_evaluation };
    enum GRID_SETUP_METHOD gsm;
    int antisymmetric_lapse, averaged_lapse, pmn_lapse, brownsville_lapse;
    int const nvar = 1, n1 = TPID::npoints_A, n2 = TPID::npoints_B,
              n3 = TPID::npoints_phi;
    int const ntotal = n1 * n2 * n3 * nvar;

#if 1
    int percent10 = 0;
#endif

    static CCTK_REAL *F = NULL;
    static derivs u, v, cf_v;
    CCTK_REAL admMass;

    if (!F) {
        CCTK_REAL up, um;
        /* Solve only when called for the first time */
        F = dvector(0, ntotal - 1);
        TCP_allocate_derivs(&u, ntotal);
        TCP_allocate_derivs(&v, ntotal);
        TCP_allocate_derivs(&cf_v, ntotal);

        printf("INFO: b = %g\n", TPID::par_b);

/* initialise to 0 */
#pragma omp parallel for num_threads(TP_OMP_THREADS)
        for (int j = 0; j < ntotal; j++) {
            cf_v.d0[j] = 0.0;
            cf_v.d1[j] = 0.0;
            cf_v.d2[j] = 0.0;
            cf_v.d3[j] = 0.0;
            cf_v.d11[j] = 0.0;
            cf_v.d12[j] = 0.0;
            cf_v.d13[j] = 0.0;
            cf_v.d22[j] = 0.0;
            cf_v.d23[j] = 0.0;
            cf_v.d33[j] = 0.0;
            v.d0[j] = 0.0;
            v.d1[j] = 0.0;
            v.d2[j] = 0.0;
            v.d3[j] = 0.0;
            v.d11[j] = 0.0;
            v.d12[j] = 0.0;
            v.d13[j] = 0.0;
            v.d22[j] = 0.0;
            v.d23[j] = 0.0;
            v.d33[j] = 0.0;
        }

        /* If bare masses are not given, iteratively solve for them given the
           target ADM masses target_M_plus and target_M_minus and with initial
           guesses given by par_m_plus and par_m_minus. */
        if (!(TPID::give_bare_mass)) {
            CCTK_REAL tmp, mp_adm_err, mm_adm_err;
            char valbuf[100];

            CCTK_REAL M_p = TPID::target_M_plus;
            CCTK_REAL M_m = TPID::target_M_minus;

            printf("Attempting to find bare masses.\n");
            printf("Target ADM masses: M_p=%g and M_m=%g\n", (double)M_p,
                   (double)M_m);
            printf("ADM mass tolerance: %g\n", (double)TPID::adm_tol);

            /* The ADM mass sums O(1) terms, so its roundoff is a few ulp; a
               tolerance under 1e-14 relative (about 50 ulp) can stall above
               the error floor. */
            if (TPID::adm_tol < 1e-14 * fmax(M_p, M_m))
                printf(
                    "WARNING: adm_tol=%g is below double precision for target "
                    "ADM masses M_p=%g, M_m=%g; the bare mass iteration may "
                    "not converge.\n",
                    (double)TPID::adm_tol, (double)M_p, (double)M_m);

            /* Loop until both ADM masses are within adm_tol of their target */
            int adm_iter = 0;
            do {
                printf("Bare masses: mp=%.15g, mm=%.15g\n", (double)*mp,
                       (double)*mm);
                TCP_Newton(nvar, n1, n2, n3, v, TPID::Newton_tol, 2);

                TCP_F_of_v(nvar, n1, n2, n3, v, F, u);

                up = TCP_PunctIntPolAtArbitPosition(0, nvar, n1, n2, n3, v,
                                                TPID::par_b, 0., 0.);
                um = TCP_PunctIntPolAtArbitPosition(0, nvar, n1, n2, n3, v,
                                                -TPID::par_b, 0., 0.);

                /* Calculate the ADM masses from the current bare mass guess */
                *mp_adm = (1 + up) * *mp + *mp * *mm / (4. * TPID::par_b);
                *mm_adm = (1 + um) * *mm + *mp * *mm / (4. * TPID::par_b);

                /* Check how far the current ADM masses are from the target */
                mp_adm_err = fabs(M_p - *mp_adm);
                mm_adm_err = fabs(M_m - *mm_adm);
                printf("ADM mass error: M_p_err=%.15g, M_m_err=%.15g\n",
                       mp_adm_err, mm_adm_err);

                if (++adm_iter >= TP_ADM_MAX_ITER &&
                    !(mp_adm_err <= TPID::adm_tol &&
                      mm_adm_err <= TPID::adm_tol)) {
                    fprintf(stderr,
                            "ERROR: bare mass iteration did not reach "
                            "adm_tol=%g in %d iterations (last errors "
                            "M_p_err=%.15g, M_m_err=%.15g). Raise adm_tol.\n",
                            (double)TPID::adm_tol, TP_ADM_MAX_ITER, mp_adm_err,
                            mm_adm_err);
                    MPI_Abort(TP_MPI_COMM, 1);
                }

                /* Invert the ADM mass equation and update the bare mass guess
                   so that it gives the correct target ADM masses */
                tmp =
                    -4 * TPID::par_b * (1 + um + up + um * up) +
                    sqrt(16 * TPID::par_b * M_m * (1 + um) * (1 + up) +
                         pow(-M_m + M_p + 4 * TPID::par_b * (1 + um) * (1 + up),
                             2));
                *mp = (tmp + M_p - M_m) / (2. * (1 + up));
                *mm = (tmp - M_p + M_m) / (2. * (1 + um));

                /* Set the par_m_plus and par_m_minus parameters */
                /*
                sprintf (valbuf,"%.17g", (double) *mp);
                CCTK_ParameterSet ("par_m_plus", "TwoPunctures", valbuf);
                sprintf (valbuf,"%.17g", (double) *mm);
                CCTK_ParameterSet ("par_m_minus", "TwoPunctures", valbuf);
                */

                TPID::par_m_plus = *mp;
                TPID::par_m_minus = *mm;

            } while (!(mp_adm_err <= TPID::adm_tol &&
                       mm_adm_err <= TPID::adm_tol));

            printf("Found bare masses.");
        }

        TCP_Newton(nvar, n1, n2, n3, v, TPID::Newton_tol, TPID::Newton_maxit);

        TCP_F_of_v(nvar, n1, n2, n3, v, F, u);

        TCP_SpecCoef(n1, n2, n3, 0, v.d0, cf_v.d0);

        printf("The two puncture masses are mp=%.17g and mm=%.17g\n", *mp, *mm);

        up = TCP_PunctIntPolAtArbitPosition(0, nvar, n1, n2, n3, v, TPID::par_b, 0.,
                                        0.);
        um = TCP_PunctIntPolAtArbitPosition(0, nvar, n1, n2, n3, v, -TPID::par_b,
                                        0., 0.);

        /* Calculate the ADM masses from the current bare mass guess */
        *mp_adm = (1 + up) * *mp + *mp * *mm / (4. * TPID::par_b);
        *mm_adm = (1 + um) * *mm + *mp * *mm / (4. * TPID::par_b);

        printf("Puncture 1 ADM mass is %g\n", *mp_adm);
        printf("Puncture 2 ADM mass is %g\n", *mm_adm);

        /* print out ADM mass, eq.: \Delta M_ADM=2*r*u=4*b*V for A=1,B=0,phi=0
         */
        admMass =
            (*mp + *mm -
             4 * TPID::par_b *
                 TCP_PunctEvalAtArbitPosition(v.d0, 0, 1, 0, 0, nvar, n1, n2, n3));
        printf("The total ADM mass is %g\n", admMass);
        *E = admMass;

        /*
          Run this in Mathematica (version 8 or later) with
            math -script <file>

          Needs["SymbolicC`"];
          co = Table["center_offset[" <> ToString[i] <> "]", {i, 0, 2}];
          r1 = co + {"par_b", 0, 0};
          r2 = co + {-"par_b", 0, 0};
          {p1, p2} = Table["par_P_" <> bh <> "[" <> ToString[i] <> "]", {bh,
          {"plus", "minus"}}, {i, 0, 2}]; {s1, s2} = Table["par_S_" <> bh <> "["
          <> ToString[i] <> "]", {bh, {"plus", "minus"}}, {i, 0, 2}];

          J = Cross[r1, p1] + Cross[r2, p2] + s1 + s2;

          JVar = Table["*J" <> ToString[i], {i, 1, 3}];
          Print[OutputForm@StringReplace[
            ToCCodeString@MapThread[CAssign[#1, CExpression[#2]] &, {JVar, J}],
            "\"" -> ""]];
         */

        *J1 = -(TPID::center_offset[2] * TPID::par_P_minus[1]) +
              TPID::center_offset[1] * TPID::par_P_minus[2] -
              TPID::center_offset[2] * TPID::par_P_plus[1] +
              TPID::center_offset[1] * TPID::par_P_plus[2] +
              TPID::par_S_minus[0] + TPID::par_S_plus[0];
        *J2 = TPID::center_offset[2] * TPID::par_P_minus[0] -
              TPID::center_offset[0] * TPID::par_P_minus[2] +
              TPID::par_b * TPID::par_P_minus[2] +
              TPID::center_offset[2] * TPID::par_P_plus[0] -
              TPID::center_offset[0] * TPID::par_P_plus[2] -
              TPID::par_b * TPID::par_P_plus[2] + TPID::par_S_minus[1] +
              TPID::par_S_plus[1];
        *J3 = -(TPID::center_offset[1] * TPID::par_P_minus[0]) +
              TPID::center_offset[0] * TPID::par_P_minus[1] -
              TPID::par_b * TPID::par_P_minus[1] -
              TPID::center_offset[1] * TPID::par_P_plus[0] +
              TPID::center_offset[0] * TPID::par_P_plus[1] +
              TPID::par_b * TPID::par_P_plus[1] + TPID::par_S_minus[2] +
              TPID::par_S_plus[2];
    }

    char fName[300];
    sprintf(fName, "%s_tpid_sol.bin", fprefix);
    FILE *write_ptr;
    write_ptr = fopen(fName, "wb");  // w for write, b for binary
    if (write_ptr == NULL) {
        fprintf(stderr,
                "ERROR: could not open '%s' for writing the TPID solver data.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }

    const TPBinHeader header =
        TPBinHeaderFromParams(par_m_plus, par_m_minus, *mp, *mm);
    TPWriteBinHeader(write_ptr, header);
    fwrite(&ntotal, sizeof(int), 1, write_ptr);
    fwrite(F, sizeof(double), ntotal - 1, write_ptr);

    fwrite(u.d0, sizeof(double), ntotal, write_ptr);
    fwrite(u.d1, sizeof(double), ntotal, write_ptr);
    fwrite(u.d2, sizeof(double), ntotal, write_ptr);
    fwrite(u.d3, sizeof(double), ntotal, write_ptr);
    fwrite(u.d11, sizeof(double), ntotal, write_ptr);
    fwrite(u.d12, sizeof(double), ntotal, write_ptr);
    fwrite(u.d13, sizeof(double), ntotal, write_ptr);
    fwrite(u.d22, sizeof(double), ntotal, write_ptr);
    fwrite(u.d23, sizeof(double), ntotal, write_ptr);
    fwrite(u.d33, sizeof(double), ntotal, write_ptr);

    fwrite(v.d0, sizeof(double), ntotal, write_ptr);
    fwrite(v.d1, sizeof(double), ntotal, write_ptr);
    fwrite(v.d2, sizeof(double), ntotal, write_ptr);
    fwrite(v.d3, sizeof(double), ntotal, write_ptr);
    fwrite(v.d11, sizeof(double), ntotal, write_ptr);
    fwrite(v.d12, sizeof(double), ntotal, write_ptr);
    fwrite(v.d13, sizeof(double), ntotal, write_ptr);
    fwrite(v.d22, sizeof(double), ntotal, write_ptr);
    fwrite(v.d23, sizeof(double), ntotal, write_ptr);
    fwrite(v.d33, sizeof(double), ntotal, write_ptr);

    fwrite(cf_v.d0, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d1, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d2, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d3, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d11, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d12, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d13, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d22, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d23, sizeof(double), ntotal, write_ptr);
    fwrite(cf_v.d33, sizeof(double), ntotal, write_ptr);
    fclose(write_ptr);

    // for(unsigned int w=0; w< ntotal-1; w++)
    //   printf("f[%d]: %f \n",w,F[w]);

    // for(unsigned int w=0; w< ntotal; w++)
    //   printf("store: u.d0[%d]: %f \n",w,u.d0[w]);

    free_dvector(F, 0, ntotal - 1);
    TCP_free_derivs(&u, ntotal);
    TCP_free_derivs(&v, ntotal);
    TCP_free_derivs(&cf_v, ntotal);

    return;
}

static void TPReadChecked(double *dst, size_t count, FILE *fp,
                          const char *fName) {
    if (fread(dst, sizeof(double), count, fp) != count) {
        fprintf(stderr,
                "ERROR: TPID solver data '%s' is truncated. Rerun the tpid "
                "solve.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }
}

void TPRestore(CCTK_REAL *&F, derivs &u, derivs &v, derivs &cf_v,
               const char *fprefix, bool mpi_bcast) {
    int rank, npes;
    MPI_Comm_rank(TP_MPI_COMM, &rank);
    MPI_Comm_size(TP_MPI_COMM, &npes);

    char fName[300];
    sprintf(fName, "%s_tpid_sol.bin", fprefix);

    int ntotal;
    FILE *read_ptr;
    read_ptr = fopen(fName, "rb");  // w for write, b for binary
    if (read_ptr == NULL) {
        // TPRestore never returns without data: callers use F, u, v, cf_v.
        fprintf(stderr,
                "ERROR: could not open TPID solver data '%s'. Run the tpid "
                "solve first or check tpid_file_prefix.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }

    if (mpi_bcast) MPI_Barrier(TP_MPI_COMM);
    if (!rank && mpi_bcast) std::cout << "TPID data read begin: " << std::endl;

    if (fread(&ntotal, sizeof(int), 1, read_ptr) != 1) ntotal = 0;
    const bool has_header = (ntotal == TP_BIN_MARKER);
    if (has_header) {
        TPCheckBinHeader(read_ptr, fName);
        if (fread(&ntotal, sizeof(int), 1, read_ptr) != 1) ntotal = 0;
    }
    if (ntotal < 2) {
        fprintf(stderr,
                "ERROR: TPID solver data '%s' has no valid array size.\n",
                fName);
        MPI_Abort(TP_MPI_COMM, 1);
    }
    if (!has_header) TPHeaderlessFile(fName, !rank || !mpi_bcast);

    F = dvector(0, ntotal - 1);
    TCP_allocate_derivs(&u, ntotal);
    TCP_allocate_derivs(&v, ntotal);
    TCP_allocate_derivs(&cf_v, ntotal);

    TPReadChecked(F, ntotal - 1, read_ptr, fName);
    TPReadChecked(u.d0, ntotal, read_ptr, fName);
    TPReadChecked(u.d1, ntotal, read_ptr, fName);
    TPReadChecked(u.d2, ntotal, read_ptr, fName);
    TPReadChecked(u.d3, ntotal, read_ptr, fName);
    TPReadChecked(u.d11, ntotal, read_ptr, fName);
    TPReadChecked(u.d12, ntotal, read_ptr, fName);
    TPReadChecked(u.d13, ntotal, read_ptr, fName);
    TPReadChecked(u.d22, ntotal, read_ptr, fName);
    TPReadChecked(u.d23, ntotal, read_ptr, fName);
    TPReadChecked(u.d33, ntotal, read_ptr, fName);

    TPReadChecked(v.d0, ntotal, read_ptr, fName);
    TPReadChecked(v.d1, ntotal, read_ptr, fName);
    TPReadChecked(v.d2, ntotal, read_ptr, fName);
    TPReadChecked(v.d3, ntotal, read_ptr, fName);
    TPReadChecked(v.d11, ntotal, read_ptr, fName);
    TPReadChecked(v.d12, ntotal, read_ptr, fName);
    TPReadChecked(v.d13, ntotal, read_ptr, fName);
    TPReadChecked(v.d22, ntotal, read_ptr, fName);
    TPReadChecked(v.d23, ntotal, read_ptr, fName);
    TPReadChecked(v.d33, ntotal, read_ptr, fName);

    TPReadChecked(cf_v.d0, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d1, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d2, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d3, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d11, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d12, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d13, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d22, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d23, ntotal, read_ptr, fName);
    TPReadChecked(cf_v.d33, ntotal, read_ptr, fName);

    if (mpi_bcast) MPI_Barrier(TP_MPI_COMM);
    if (!rank && mpi_bcast)
        std::cout << "TPID solver successfully restored: " << std::endl;

    return;
}
