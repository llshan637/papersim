#include "mc.hpp"
#include "../misc/formatter.hpp"

#include <fstream>
#include <iostream>

void MCSimulation::PrintSpin(const std::string &filename)
{
    std::fstream fs;
    fs.open(filename, std::ios::out);
    for (unsigned int i = 0; i < Ns_; ++i)
    {
        fs << lattice_pt_[i][0] << '\t' << lattice_pt_[i][1] << '\t' << spin_[i] << '\n';
    }
    fs.close();
}

void MCSimulation::PrintLattice(std::ostream &os)
{
    os << "Number of bond type: " << N_bond_type_ << std::endl;
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        os << "bond_type=" << i << " dr=(" << nb_dr_[i][0] << ',' << nb_dr_[i][1] << ") R=" << nb_R_[i] << std::endl;
    }

    os << "Number of bond type: " << N_bond_type_ << std::endl;
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        os << "clock_order=" << i << " type=" << clock_order_[i]
           << " dr=(" << nb_dr_[clock_order_[i]][0] << ',' << nb_dr_[clock_order_[i]][1] << ") R=" << nb_R_[clock_order_[i]] << " rho=" << clock_rho_[i] << std::endl;
    }

    // histogram of bond type
    // std::vector<int> hist(N_bond_type_, 0);
    // std::vector<std::vector<int>> hist_bond(N_bond_type_);
    // for (unsigned int i = 0; i < Ns_; ++i)
    //     for (unsigned int j = i; j < Ns_; ++j)
    //     {
    //         if (i == j)
    //             continue;
    //         int bond_type = GetBondType(lattice_pt_[j][0] - lattice_pt_[i][0], lattice_pt_[j][1] - lattice_pt_[i][1]) - 1;
    //         ++hist[bond_type];
    //         hist_bond[bond_type].push_back(GetBondIndex(i, j));
    //     }

    // int sum = 0;
    // for (unsigned int i = 0; i < N_bond_type_; ++i)
    // {
    //     sum += hist[i];
    //     os << "hist[" << i << "]=" << hist[i] << std::endl;
    // }
    // os << "sum=" << sum << std::endl;

    // for (unsigned int i = 0; i < N_bond_type_; ++i)
    // {
    //     for (unsigned int j = 0; j < hist_bond[i].size(); ++j)
    //         os << "hist_bond[" << i << "]=" << hist_bond[i][j] << '\t';
    //     os << std::endl;
    // }
}

void MCSimulation::FormatData(std::ostream &os, bool print_header, bool print_parameter)
{
    ComputeComposite();

    OutputTable output_formatter;

    if (print_parameter)
    {
        output_formatter.Add("L", L_);
        output_formatter.Add("T", T_);
        output_formatter.Add("J", J_);
        output_formatter.Add("sigma", sigma_);
        output_formatter.Add("seed", seed_);
    }

    // energy density
    output_formatter.Add("E1", mc_data_.E1.Mean());
    output_formatter.Add("E1_err", mc_data_.E1.Error());
    output_formatter.Add("E2", mc_data_.E2.Mean());
    output_formatter.Add("E2_err", mc_data_.E2.Error());
    output_formatter.Add("C", mc_data_.C.Mean());
    output_formatter.Add("C_err", mc_data_.C.Error());

    output_formatter.Add("E1_nn", mc_data_.E1_nn.Mean());
    output_formatter.Add("E1_nn_err", mc_data_.E1_nn.Error());
    output_formatter.Add("E1_nn_cor", mc_data_.E1_nn.Correlation());
    output_formatter.Add("E1_nn_tau", mc_data_.E1_nn.Tau());
    output_formatter.Add("E2_nn", mc_data_.E2_nn.Mean());
    output_formatter.Add("E2_nn_err", mc_data_.E2_nn.Error());
    output_formatter.Add("E2_nn_cor", mc_data_.E2_nn.Correlation());
    output_formatter.Add("E2_nn_tau", mc_data_.E2_nn.Tau());
    output_formatter.Add("C_nn", mc_data_.C_nn.Mean());
    output_formatter.Add("C_nn_err", mc_data_.C_nn.Error());

    output_formatter.Add("E1_nnn", mc_data_.E1_nnn.Mean());
    output_formatter.Add("E1_nnn_err", mc_data_.E1_nnn.Error());
    output_formatter.Add("E1_nnn_cor", mc_data_.E1_nnn.Correlation());
    output_formatter.Add("E1_nnn_tau", mc_data_.E1_nnn.Tau());
    output_formatter.Add("E2_nnn", mc_data_.E2_nnn.Mean());
    output_formatter.Add("E2_nnn_err", mc_data_.E2_nnn.Error());
    output_formatter.Add("E2_nnn_cor", mc_data_.E2_nnn.Correlation());
    output_formatter.Add("E2_nnn_tau", mc_data_.E2_nnn.Tau());
    output_formatter.Add("C_nnn", mc_data_.C_nnn.Mean());
    output_formatter.Add("C_nnn_err", mc_data_.C_nnn.Error());

    // magnetization density
    output_formatter.Add("M1", mc_data_.M1.Mean());
    output_formatter.Add("M1_err", mc_data_.M1.Error());
    output_formatter.Add("M1_cor", mc_data_.M1.Correlation());
    output_formatter.Add("M1_tau", mc_data_.M1.Tau());
    output_formatter.Add("M2", mc_data_.M2.Mean());
    output_formatter.Add("M2_err", mc_data_.M2.Error());
    output_formatter.Add("M2_cor", mc_data_.M2.Correlation());
    output_formatter.Add("M2_tau", mc_data_.M2.Tau());
    output_formatter.Add("M4", mc_data_.M4.Mean());
    output_formatter.Add("M4_err", mc_data_.M4.Error());
    output_formatter.Add("M4_cor", mc_data_.M4.Correlation());
    output_formatter.Add("M4_tau", mc_data_.M4.Tau());

    output_formatter.Add("chi_m", mc_data_.chi_m.Mean());
    output_formatter.Add("chi_m_err", mc_data_.chi_m.Error());

    output_formatter.Add("Qm", mc_data_.Qm.Mean());
    output_formatter.Add("Qm_err", mc_data_.Qm.Error());

    // temperature derivatives
    output_formatter.Add("dlnM1/dT", mc_data_.dlnM1_dT.Mean());
    output_formatter.Add("dlnM1/dT_err", mc_data_.dlnM1_dT.Error());
    output_formatter.Add("dlnM2/dT", mc_data_.dlnM2_dT.Mean());
    output_formatter.Add("dlnM2/dT_err", mc_data_.dlnM2_dT.Error());
    output_formatter.Add("dlnM4/dT", mc_data_.dlnM4_dT.Mean());
    output_formatter.Add("dlnM4/dT_err", mc_data_.dlnM4_dT.Error());

    output_formatter.Add("dM1/dT", mc_data_.dM1_dT.Mean());
    output_formatter.Add("dM1/dT_err", mc_data_.dM1_dT.Error());
    output_formatter.Add("dM2/dT", mc_data_.dM2_dT.Mean());
    output_formatter.Add("dM2/dT_err", mc_data_.dM2_dT.Error());
    output_formatter.Add("dM4/dT", mc_data_.dM4_dT.Mean());
    output_formatter.Add("dM4/dT_err", mc_data_.dM4_dT.Error());

    output_formatter.Add("dQm/dT", mc_data_.dQm_dT.Mean());
    output_formatter.Add("dQm/dT_err", mc_data_.dQm_dT.Error());
    output_formatter.Add("dg/dT", mc_data_.dg_dT.Mean());
    output_formatter.Add("dg/dT_err", mc_data_.dg_dT.Error());

    output_formatter.Add("M2_k_min", mc_data_.M2_k_min.Mean());
    output_formatter.Add("M2_k_min_err", mc_data_.M2_k_min.Error());

    output_formatter.Add("corr2", mc_data_.corr_length_2nd.Mean());
    output_formatter.Add("corr2_err", mc_data_.corr_length_2nd.Error());

    output_formatter.Add("C1_1st", mc_data_.C1_1st.Mean());
    output_formatter.Add("C1_1st_err", mc_data_.C1_1st.Error());
    output_formatter.Add("C2_1st", mc_data_.C2_1st.Mean());
    output_formatter.Add("C2_1st_err", mc_data_.C2_1st.Error());
    output_formatter.Add("chi_C1st", mc_data_.chi_C1st.Mean());
    output_formatter.Add("chi_C1st_err", mc_data_.chi_C1st.Error());
    // output_formatter.Add("C_1st_chi", mc_data_.C2_1st.Mean() - mc_data_.C1_1st.Mean() * mc_data_.C1_1st.Mean());

    output_formatter.Add("C1_2nd", mc_data_.C1_2nd.Mean());
    output_formatter.Add("C1_2nd_err", mc_data_.C1_2nd.Error());
    output_formatter.Add("C2_2nd", mc_data_.C2_2nd.Mean());
    output_formatter.Add("C2_2nd_err", mc_data_.C2_2nd.Error());
    output_formatter.Add("chi_C2nd", mc_data_.chi_C2nd.Mean());
    output_formatter.Add("chi_C2nd_err", mc_data_.chi_C2nd.Error());

    // output_formatter.Add("C_2nd_chi", mc_data_.C2_2nd.Mean() - mc_data_.C1_2nd.Mean() * mc_data_.C1_2nd.Mean());

    output_formatter.Add("C12", mc_data_.C12_ratio.Mean());
    output_formatter.Add("C12_err", mc_data_.C12_ratio.Error());

    output_formatter.Add("Qc", mc_data_.Qc_ratio.Mean());
    output_formatter.Add("Qc_err", mc_data_.Qc_ratio.Error());

    output_formatter.Add("S2", mc_data_.S2.Mean());
    output_formatter.Add("S2_err", mc_data_.S2.Error());
    output_formatter.Add("S4", mc_data_.S4.Mean());
    output_formatter.Add("S4_err", mc_data_.S4.Error());

    output_formatter.Add("S2_ex", mc_data_.S2_ex.Mean());
    output_formatter.Add("S2_ex_err", mc_data_.S2_ex.Error());
    output_formatter.Add("S4_ex", mc_data_.S4_ex.Mean());
    output_formatter.Add("S4_ex_err", mc_data_.S4_ex.Error());

    output_formatter.Add("V1", mc_data_.V1.Mean());
    output_formatter.Add("V1_err", mc_data_.V1.Error());
    output_formatter.Add("V2", mc_data_.V2.Mean());
    output_formatter.Add("V2_err", mc_data_.V2.Error());
    output_formatter.Add("chi_V", mc_data_.chi_V.Mean());
    output_formatter.Add("chi_V_err", mc_data_.chi_V.Error());

    output_formatter.Add("gs1", mc_data_.gs1.Mean());
    output_formatter.Add("gs1_err", mc_data_.gs1.Error());
    output_formatter.Add("gs2", mc_data_.gs2.Mean());
    output_formatter.Add("gs2_err", mc_data_.gs2.Error());
    output_formatter.Add("Qs", mc_data_.Qs.Mean());
    output_formatter.Add("Qs_err", mc_data_.Qs.Error());

    output_formatter.Add("M_phi_1", mc_data_.M_phi_1.Mean());
    output_formatter.Add("M_phi_1_err", mc_data_.M_phi_1.Error());
    output_formatter.Add("M_phi_2", mc_data_.M_phi_2.Mean());
    output_formatter.Add("M_phi_2_err", mc_data_.M_phi_2.Error());
    output_formatter.Add("M_phi_4", mc_data_.M_phi_4.Mean());
    output_formatter.Add("M_phi_4_err", mc_data_.M_phi_4.Error());

    output_formatter.Add("M_phi_abs", mc_data_.M_phi_abs.Mean());
    output_formatter.Add("M_phi_abs_err", mc_data_.M_phi_abs.Error());

    output_formatter.Add("chi_m_phi", mc_data_.chi_m_phi.Mean());
    output_formatter.Add("chi_m_phi_err", mc_data_.chi_m_phi.Error());
    output_formatter.Add("U_m_phi", mc_data_.U_m_phi.Mean());
    output_formatter.Add("U_phi_err", mc_data_.U_m_phi.Error());

    output_formatter.Add("MR_1", mc_data_.MR_1.Mean());
    output_formatter.Add("MR_1_err", mc_data_.MR_1.Error());

    output_formatter.Add("M_phi_abs", mc_data_.M_phi_abs.Mean());
    output_formatter.Add("M_phi_abs_err", mc_data_.M_phi_abs.Error());

    output_formatter.Add("dtheta1", mc_data_.d_theta1.Mean());
    output_formatter.Add("dtheta1_err", mc_data_.d_theta1.Error());
    output_formatter.Add("dtheta2", mc_data_.d_theta2.Mean());
    output_formatter.Add("dtheta2_err", mc_data_.d_theta2.Error());
    output_formatter.Add("dtheta4", mc_data_.d_theta4.Mean());
    output_formatter.Add("dtheta4_err", mc_data_.d_theta4.Error());

    output_formatter.Add("dtheta_var", mc_data_.d_theta_var.Mean());
    output_formatter.Add("dtheta_var_err", mc_data_.d_theta_var.Error());

    output_formatter.Add("Complexity", complexity_.Mean());
    output_formatter.Add("N_sample", mc_data_.E1_nn.count());
    output_formatter.Add("update_time", update_time_);

    output_formatter.Print(os, print_header);
}

void MCSimulation::PrintData(const std::string &filename, bool print_header, bool print_parameter)
{
    std::fstream fs;
    fs.open(filename, std::ios::out);
    FormatData(fs, print_header, print_parameter);
    fs.close();
}

void MCSimulation::AddData(const std::string &filename, bool print_header, bool print_parameter)
{
    std::fstream fs;
    fs.open(filename, std::ios::out | std::ios::app);
    FormatData(fs, print_header, print_parameter);
    fs.close();
}

void MCSimulation::PrintCorrelation(const std::string &filename)
{
    std::fstream fs;
    fs.open(filename, std::ios::out);
    for (unsigned int i = 0; i < n_corr_; ++i)
    {
        fs << i << '\t' << correlation_[i].Mean() << '\t' << correlation_[i].Error() << '\t';
        fs << correlation_[i].Mean() - mc_data_.M1.Mean() * mc_data_.M1.Mean() << '\n';
    }
    fs.close();
}