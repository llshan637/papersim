#pragma once

#include "error_analysis/binning.hpp"
#include "error_analysis/jackknife.hpp"

typedef mc_error_analysis::Binning MCObs;
typedef mc_error_analysis::Jackknife CompositeMCObs;

class MCData
{
public:
    MCData();

    void Init();

    // energy
    MCObs E1, E2;
    MCObs E1_nn, E2_nn;
    MCObs E1_nnn, E2_nnn;
    CompositeMCObs C, C_nn, C_nnn;

    // magnetization
    MCObs M1, M2, M4;
    CompositeMCObs chi_m;
    CompositeMCObs Qm; // binder ratio: <M2>^2/<M4>
    CompositeMCObs gm; // binder ratio: 2 - <M4>/<M2>^2

    MCObs M1H, M2H, M4H;
    CompositeMCObs dlnM1_dT, dlnM2_dT, dlnM4_dT;
    CompositeMCObs dM1_dT, dM2_dT, dM4_dT;
    CompositeMCObs dQm_dT;
    CompositeMCObs dg_dT;

    // magnetization 2nd moment
    MCObs M2_k_min;
    CompositeMCObs corr_length_2nd;

    // magnetization phase
    MCObs M_phi_1, M_phi_2, M_phi_4;
    MCObs M_phi_abs;
    CompositeMCObs chi_m_phi;
    CompositeMCObs U_m_phi;

    MCObs MR_1;

    // sublattice magnetization
    MCObs d_theta1, d_theta2, d_theta4;
    MCObs d_theta_var;

    // SW cluster
    MCObs C1_1st, C2_1st; // largest cluster size
    MCObs C1_2nd, C2_2nd; // second largest cluster size
    MCObs C12_ratio;      // ratio between largest and second largest cluster size
    CompositeMCObs chi_C1st, chi_C2nd;
    CompositeMCObs Qc_ratio; // <C2>/<C1>
    MCObs S2, S4;            // cluster fluctuations
    MCObs S2_ex, S4_ex;      // cluster fluctuations exluding the largest cluster

    // vortex density
    MCObs V1, V2;
    CompositeMCObs chi_V;

    // correlation
    MCObs gs1, gs2;
    CompositeMCObs Qs;
};