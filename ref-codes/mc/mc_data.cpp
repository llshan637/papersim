#include "mc_data.hpp"

MCData::MCData()
{
    Init();
}

void MCData::Init()
{
    E1.Init("E1", "total energy");
    E2.Init("E2", "total energy square");
    C.Init("C", "heat capacity per spin");

    E1_nn.Init("E1_nn", "total energy");
    E2_nn.Init("E2_nn", "total energy square");
    C_nn.Init("C", "heat capacity per spin");

    E1_nnn.Init("E1_nnn", "total energy for next nearest neighbor");
    E2_nnn.Init("E2_nnn", "total energy square for next nearest neighbor");
    C_nnn.Init("C_nnn", "heat capacity per spin for next nearest neighbor");

    M1.Init("M1", "magnetization");
    M2.Init("M2", "magnetization square");
    M4.Init("M4", "magnetization quadrupole");

    M1H.Init("M1H", "magnetization times energy");
    M2H.Init("M2H", "magnetization square times energy");
    M4H.Init("M4H", "magnetization quadrupole times energy");

    chi_m.Init("chi", "Susceptibility");
    Qm.Init("Qm", "Binder Ratio");

    dM2_dT.Init("dM2_dT", "dM2/dT");
    dg_dT.Init("dg_dT", "dB4/dT");

    C1_1st.Init("C1_1st", "size of the largest cluster");
    C2_1st.Init("C2_1st", "size sqaure of the largest cluster");
    C1_2nd.Init("C1_2nd", "size of the second largest cluster");
    C2_2nd.Init("C2_2nd", "size sqaure of the second largest cluster");
    C12_ratio.Init("C12_ratio", "size of the second largest cluster/size of the largest cluster");

    S2.Init("S2", "cluster size square excluding the largest cluster");
    S4.Init("S4", "cluster size quadrupole excluding the largest cluster");

    S2_ex.Init("S2_ex", "size of the largest cluster excluding the largest cluster");
    S4_ex.Init("S4_ex", "size of the second largest cluster excluding the largest cluster");

    M2_k_min.Init("M2_k_min", "magnetization 2nd moment M^2(k_min)");
    corr_length_2nd.Init("corr_length_2nd", "2nd moment correlation length");

    V1.Init("V1", "vortex density");
    V2.Init("V2", "vortex density square");

    gs1.Init("gs1", "gs(L/4)");
    gs2.Init("gs2", "gs(L/2)");
}
