// Definitions of the solver-owned TPID parameters for the TwoPunctures tests.
#include <string>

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
