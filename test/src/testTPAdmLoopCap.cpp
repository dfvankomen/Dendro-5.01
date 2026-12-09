// Regression test for the bare mass iteration in TPStore: with adm_tol below
// what double can reach the ADM mass error stalls at roundoff, so the loop
// must hit its iteration cap and abort instead of running forever.
// Oracle: expectAbort.sh needs a non-zero exit and the text "did not reach
// adm_tol" (CMakeLists.txt); exit 0 means TPStore returned.
#include <cstdio>

#include "TwoPunctures.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    TPID::par_b             = 3.0;
    TPID::par_m_plus        = 0.48;
    TPID::par_m_minus       = 0.48;
    TPID::par_P_plus[1]     = 0.11;
    TPID::par_P_minus[1]    = -0.11;
    TPID::target_M_plus     = 0.5;
    TPID::target_M_minus    = 0.5;
    TPID::give_bare_mass    = 0;
    TPID::initial_lapse     = 2;
    TPID::initial_lapse_psi_exponent = -2.0;
    TPID::grid_setup_method = EVALUATION;
    TPID::Newton_tol        = 1e-7;
    TPID::adm_tol           = 3e-16;
    TPID::npoints_A         = 8;
    TPID::npoints_B         = 8;
    TPID::npoints_phi       = 4;

    double mp, mm, mp_adm, mm_adm, E, J1, J2, J3;
    TPStore(&mp, &mm, &mp_adm, &mm_adm, &E, &J1, &J2, &J3,
            argc > 1 ? argv[1] : "tp_adm_loop");
    printf("RETURNED_WITHOUT_ABORT\n");
    MPI_Finalize();
    return 0;
}
