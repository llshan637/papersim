#include "mc.hpp"

void MCSimulation::Measure()
{
    ComputeEnergyAndMagnetization();
    ComputeCluster();
    // ComputeVortex();
    // ComputeCorrelation();
    // ComputeSublatticeMagnetization();
}


void MCSimulation::ComputeEnergyAndMagnetization()
{
    // compute energy density
    double E_nn = 0;
    double E_nnn = 0;
    for (unsigned int site_i = 0; site_i < Ns_; site_i++)
    {
        int xi = lattice_pt_[site_i][0];
        int yi = lattice_pt_[site_i][1];

        // total energy of nearest neighbor (clock ordered bond 0~3)
        for (unsigned int b = 0; b < 4; b++)
        {
            int dx = nb_dr_[clock_order_[b]][0];
            int dy = nb_dr_[clock_order_[b]][1];

            int xj = mod(xi + dx, L_);
            int yj = mod(yi + dy, L_);
            int site_j = GetSpinIndex(xj, yj);

            E_nn += -nb_J_[clock_order_[b]] * dot(spin_[site_i], spin_[site_j]);
        }

        // total energy of next nearest neighbor (clock ordered bond 4~7)
        for (unsigned int b = 4; b < 8; b++)
        {
            int dx = nb_dr_[clock_order_[b]][0];
            int dy = nb_dr_[clock_order_[b]][1];

            int xj = mod(xi + dx, L_);
            int yj = mod(yi + dy, L_);
            int site_j = GetSpinIndex(xj, yj);

            E_nnn += -nb_J_[clock_order_[b]] * dot(spin_[site_i], spin_[site_j]);
        }
    }
    E_nn /= 2.0 * Ns_;
    E_nnn /= 2.0 * Ns_;

    double E = E_nn + E_nnn;

    mc_data_.E1 << E;
    mc_data_.E2 << E * E;

    mc_data_.E1_nn << E_nn;
    mc_data_.E2_nn << E_nn * E_nn;

    mc_data_.E1_nnn << E_nnn;
    mc_data_.E2_nnn << E_nnn * E_nnn;

    // compute magnetization density
    SpinType m({0, 0});
    for (unsigned int i = 0; i < Ns_; i++)
        m += spin_[i];
    double m1 = m.norm() / (double)Ns_;

    // magnetization phase might not be useful in this case
    double phi = atan2(m[1], m[0]);
    double m_phi = cos(phi);

    m_hist_.AddData(m1);

    mc_data_.M1 << m1;
    mc_data_.M2 << m1 * m1;
    mc_data_.M4 << m1 * m1 * m1 * m1;

    mc_data_.M1H << m1 * (E * Ns_);
    mc_data_.M2H << (m1 * m1) * (E * Ns_);
    mc_data_.M4H << (m1 * m1 * m1 * m1) * (E * Ns_);

    // magnetization angle
    mc_data_.M_phi_1 << m_phi;
    mc_data_.M_phi_2 << m_phi * m_phi;
    mc_data_.M_phi_4 << m_phi * m_phi * m_phi * m_phi;

    mc_data_.M_phi_abs << fabs(m_phi);

    mc_data_.MR_1 << m_phi * m1;

    // M(k_min)
    SpinType mq_c({0, 0});
    SpinType mq_s({0, 0});
    for (unsigned int i = 0; i < Ns_; i++)
    {
        mq_c += cos_k_min_x_[lattice_pt_[i][0]] * spin_[i];
        mq_s += sin_k_min_x_[lattice_pt_[i][0]] * spin_[i];
    }
    mq_c /= (double)Ns_;
    mq_s /= (double)Ns_;

    double M2_k_min = 0;
    for (unsigned int s = 0; s < 2; s++)
        M2_k_min += pow(mq_c[s], 2) + pow(mq_s[s], 2);

    if (M2_k_min > m1 * m1)
    {
        std::cout << "Error: M" << std::endl;
    }

    mc_data_.M2_k_min << M2_k_min;
}

void MCSimulation::ComputeSublatticeMagnetization()
{
    // Compute the sublattice magnetization only when L can be divided by 8;
    if (L_ % 8 != 0)
        return;
    unsigned int L_sub = L_ / 8;
    unsigned int Ns_sub = L_sub * L_sub;

    // total magnetization angle
    SpinType m({0, 0});
    for (unsigned int i = 0; i < Ns_; i++)
        m += spin_[i];
    m /= (double)Ns_;

    double theta = atan2(m[1], m[0]);

    double sum1_theta = 0;
    double sum2_theta = 0;
    double sum4_theta = 0;
    for (unsigned int x = 0; x < L_; x += L_sub)
        for (unsigned int y = 0; y < L_; y += L_sub)
        {
            SpinType m_sub({0, 0});
            for (unsigned int dx = 0; dx < L_sub; dx++)
                for (unsigned int dy = 0; dy < L_sub; dy++)
                {
                    int spin_idx = GetSpinIndex(x + dx, y + dy);
                    m_sub += spin_[spin_idx];
                }
            m_sub /= (double)Ns_sub;

            double theta_sub = atan2(m_sub[1], m_sub[0]);
            double d_theta = theta - theta_sub;
            sum1_theta += d_theta;
            sum2_theta += d_theta * d_theta;
            sum4_theta += d_theta * d_theta * d_theta * d_theta;
        }
    sum1_theta /= 64;
    sum2_theta /= 64;
    sum4_theta /= 64;

    double var = sum2_theta - pow(sum1_theta, 2);
    mc_data_.d_theta1 << sum1_theta;
    mc_data_.d_theta2 << sum2_theta;
    mc_data_.d_theta4 << sum4_theta;
    mc_data_.d_theta_var << var;
}

void MCSimulation::ComputeCluster()
{
    double cluster_1st = 0;
    double cluster_2nd = 0;
    int n_cluster = 0;
    double S2 = 0;
    double S4 = 0;

    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        double label = clusters_.GetLabel(site_i);
        if (label < 0)
        {
            double cluster_size = -label;
            cluster_hist_.AddData(cluster_size);

            if (cluster_1st < cluster_size)
            {
                cluster_2nd = cluster_1st;
                cluster_1st = cluster_size;
            }
            else if (cluster_2nd < cluster_size)
            {
                cluster_2nd = cluster_size;
            }

            n_cluster++;
            S2 += cluster_size * cluster_size;
            S4 += cluster_size * cluster_size * cluster_size * cluster_size;
        }
    }
    mc_data_.C1_1st << cluster_1st;
    mc_data_.C2_1st << cluster_1st * cluster_1st;
    mc_data_.C1_2nd << cluster_2nd;
    mc_data_.C2_2nd << cluster_2nd * cluster_2nd;

    mc_data_.C12_ratio << cluster_2nd / cluster_1st;

    mc_data_.S2 << S2 / (double)Ns_ / (double)Ns_;
    mc_data_.S4 << S4 / (double)Ns_ / (double)Ns_ / (double)Ns_ / (double)Ns_;

    // excluding the largest cluster
    S2 -= cluster_1st * cluster_1st;
    S4 -= cluster_1st * cluster_1st * cluster_1st * cluster_1st;

    mc_data_.S2_ex << S2 / (double)Ns_ / (double)Ns_;
    mc_data_.S4_ex << S4 / (double)Ns_ / (double)Ns_ / (double)Ns_ / (double)Ns_;
}

// vortex density might not be useful
void MCSimulation::ComputeVortex()
{
    int n_vortex = 0;
    int n_antivortex = 0;
    int n_novortex = 0;

    // go through all plaquettes
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        int xi = lattice_pt_[site_i][0];
        int yi = lattice_pt_[site_i][1];

        int xj = mod(xi + 1, L_);
        int yj = yi;
        int site_j = GetSpinIndex(xj, yj);

        int xk = mod(xi + 1, L_);
        int yk = mod(yi + 1, L_);
        int site_k = GetSpinIndex(xk, yk);

        int xl = xi;
        int yl = mod(yi + 1, L_);
        int site_l = GetSpinIndex(xl, yl);

        double V = AngleDifference(site_j, site_i) + AngleDifference(site_k, site_j) + AngleDifference(site_l, site_k) + AngleDifference(site_i, site_l);
        int winding = round(V / (2 * M_PI));
        // std::cout << site_i << '\t' << V << std::endl;

        if (winding == 1)
        {
            n_vortex++;
            // std::cout << "Vortex: " << V << std::endl;
        }
        else if (winding == -1)
        {
            n_antivortex++;
            // std::cout << "Antivortex: " << V << std::endl;
        }
        else
        {
            n_novortex++;
        }
    }

    // if (n_novortex + n_antivortex + n_vortex != Ns_)
    // {
    //     std::cerr << "Warning inconsistent number of vortex" << n_novortex + n_antivortex + n_vortex << std::endl;
    // }
    // if (n_vortex != n_antivortex)
    // {
    //     std::cerr << "Warning: number of vortex is not equal to number of anti-vortex." << std::endl;
    //     std::cerr << "Vortex: " << n_vortex << " Antivortex: " << n_antivortex << std::endl;
    //     PrintSpin("spin.dat");
    //     exit(1);
    // }
    double rho = (n_vortex + n_antivortex) / (double)Ns_;
    mc_data_.V1 << rho;
    mc_data_.V2 << rho * rho;
}

void MCSimulation::ComputeCorrelation()
{
    unsigned int n_corr_sample = 100;

    double gs1, gs2;
    gs1 = gs2 = 0;
    for (unsigned int n = 0; n < n_corr_sample; n++)
    {
        unsigned int site_i = floor(rng_.doub() * Ns_);
        int site_j;
        site_j = GetSpinIndex(mod(lattice_pt_[site_i][0] + L_ / 4., L_), lattice_pt_[site_i][1]);
        gs1 += dot(spin_[site_i], spin_[site_j]);
        site_j = GetSpinIndex(lattice_pt_[site_i][0], mod(lattice_pt_[site_i][1] + L_ / 4., L_));
        gs1 += dot(spin_[site_i], spin_[site_j]);
        // site_j = GetSpinIndex(mod(lattice_pt_[i][0] - L_ / 4., L_), lattice_pt_[i][1]);
        // gs1 += dot(spin_[i], spin_[site_j]);
        // site_j = GetSpinIndex(lattice_pt_[i][0], mod(lattice_pt_[i][1] - L_ / 4., L_));
        // gs1 += dot(spin_[i], spin_[site_j]);

        site_j = GetSpinIndex(mod(lattice_pt_[site_i][0] + L_ / 2., L_), lattice_pt_[site_i][1]);
        gs2 += dot(spin_[site_i], spin_[site_j]);
        site_j = GetSpinIndex(lattice_pt_[site_i][0], mod(lattice_pt_[site_i][1] + L_ / 2., L_));
        gs2 += dot(spin_[site_i], spin_[site_j]);
        // site_j = GetSpinIndex(mod(lattice_pt_[i][0] - L_ / 2., L_), lattice_pt_[i][1]);
        // gs2 += dot(spin_[i], spin_[site_j]);
        // site_j = GetSpinIndex(lattice_pt_[i][0], mod(lattice_pt_[i][1] - L_ / 2., L_));
        // gs2 += dot(spin_[i], spin_[site_j]);
    }
    gs1 /= 2.0 * n_corr_sample;
    gs2 /= 2.0 * n_corr_sample;

    mc_data_.gs1 << gs1;
    mc_data_.gs2 << gs2;

    int site_j;
    std::vector<double> corr(n_corr_, 0);
    for (unsigned int n = 0; n < n_corr_sample; n++)
    {
        unsigned int site_i = floor(rng_.doub() * Ns_);
        for (unsigned int dx = 0; dx < n_corr_; dx++)
        {
            site_j = GetSpinIndex(mod(lattice_pt_[site_i][0] + dx, L_), lattice_pt_[site_i][1]);
            corr[dx] += dot(spin_[site_i], spin_[site_j]);

            site_j = GetSpinIndex(mod(lattice_pt_[site_i][0] - dx, L_), lattice_pt_[site_i][1]);
            corr[dx] += dot(spin_[site_i], spin_[site_j]);
        }

        for (unsigned int dy = 0; dy < n_corr_; dy++)
        {
            site_j = GetSpinIndex(lattice_pt_[site_i][0], mod(lattice_pt_[site_i][1] + dy, L_));
            corr[dy] += dot(spin_[site_i], spin_[site_j]);

            site_j = GetSpinIndex(lattice_pt_[site_i][0], mod(lattice_pt_[site_i][1] - dy, L_));
            corr[dy] += dot(spin_[site_i], spin_[site_j]);
        }
    }

    for (unsigned int dr = 0; dr < n_corr_; dr++)
    {
        correlation_[dr] << corr[dr] / 4.0 / (double)n_corr_sample;
    }
}

void MCSimulation::ComputeComposite()
{
    // specific heat
    std::vector<double> E1, E2;
    mc_error_analysis::BuildJackknife(mc_data_.E1, E1);
    mc_error_analysis::BuildJackknife(mc_data_.E2, E2);
    mc_data_.C.JackknifeAnalysis(E1.size(), [E1, E2, this](int i)
                                 { return (E2[i] - E1[i] * E1[i]) * beta_ * beta_ * Ns_; });

    std::vector<double> E1_nn, E2_nn;
    mc_error_analysis::BuildJackknife(mc_data_.E1_nn, E1_nn);
    mc_error_analysis::BuildJackknife(mc_data_.E2_nn, E2_nn);
    mc_data_.C_nn.JackknifeAnalysis(E1_nn.size(), [E1_nn, E2_nn, this](int i)
                                    { return (E2_nn[i] - E1_nn[i] * E1_nn[i]) * beta_ * beta_ * Ns_; });

    std::vector<double> E1_nnn, E2_nnn;
    mc_error_analysis::BuildJackknife(mc_data_.E1_nnn, E1_nnn);
    mc_error_analysis::BuildJackknife(mc_data_.E2_nnn, E2_nnn);
    mc_data_.C_nnn.JackknifeAnalysis(E1_nnn.size(), [E1_nnn, E2_nnn, this](int i)
                                     { return (E2_nnn[i] - E1_nnn[i] * E1_nnn[i]) * beta_ * beta_ * Ns_; });

    // normalize energy bins
    for (auto &e_bin : E1)
        e_bin *= Ns_;

    // susceptibility, binder ratio
    std::vector<double> M1, M2, M4;
    mc_error_analysis::BuildJackknife(mc_data_.M1, M1);
    mc_error_analysis::BuildJackknife(mc_data_.M2, M2);
    mc_error_analysis::BuildJackknife(mc_data_.M4, M4);

    mc_data_.chi_m.JackknifeAnalysis(M1.size(), [M1, M2, this](int i)
                                     { return (M2[i] - M1[i] * M1[i]) * beta_ * Ns_; });

    mc_data_.gm.JackknifeAnalysis(M2.size(), [M2, M4, this](int i)
                                  { return 2 - M4[i] / (M2[i] * M2[i]); });
    mc_data_.Qm.JackknifeAnalysis(M2.size(), [M2, M4, this](int i)
                                  { return M2[i] * M2[i] / M4[i]; });

    // temperature derivatives
    std::vector<double> M1H, M2H, M4H;
    mc_error_analysis::BuildJackknife(mc_data_.M1H, M1H);
    mc_error_analysis::BuildJackknife(mc_data_.M2H, M2H);
    mc_error_analysis::BuildJackknife(mc_data_.M4H, M4H);

    // dlnM1/dT = beta^2 (<M1H>/<M1> - <E>)
    mc_data_.dlnM1_dT.JackknifeAnalysis(M1H.size(), [M1H, M1, E1, this](int i)
                                        { return beta_ * beta_ * (M1H[i] / M1[i] - E1[i]); });
    mc_data_.dlnM2_dT.JackknifeAnalysis(M2H.size(), [M2H, M2, E1, this](int i)
                                        { return beta_ * beta_ * (M2H[i] / M2[i] - E1[i]); });
    mc_data_.dlnM4_dT.JackknifeAnalysis(M4H.size(), [M4H, M4, E1, this](int i)
                                        { return beta_ * beta_ * (M4H[i] / M4[i] - E1[i]); });

    // dM/dT = beta^2 (<MH> - <E><M>)
    mc_data_.dM1_dT.JackknifeAnalysis(M1H.size(), [M1H, M1, E1, this](int i)
                                      { return beta_ * beta_ * (M1H[i] - E1[i] * M1[i]); });
    mc_data_.dM2_dT.JackknifeAnalysis(M2H.size(), [M2H, M2, E1, this](int i)
                                      { return beta_ * beta_ * (M2H[i] - E1[i] * M2[i]); });
    mc_data_.dM4_dT.JackknifeAnalysis(M4H.size(), [M4H, M4, E1, this](int i)
                                      { return beta_ * beta_ * (M4H[i] - E1[i] * M4[i]); });

    // dQm/dT
    mc_data_.dQm_dT.JackknifeAnalysis(M4H.size(), [M2H, M4H, M2, M4, E1, this](int i)
                                      { return -beta_ * beta_ * (M2[i] * M2[i] * E1[i] / M4[i] + M2[i] * M2[i] * M4H[i] / pow(M4[i], 2) - 2 * M2[i] * M2H[i] / M4[i]); });

    // dg/dT
    mc_data_.dg_dT.JackknifeAnalysis(M4H.size(), [M2H, M4H, M2, M4, E1, this](int i)
                                     { return beta_ * beta_ * (-M4H[i] / pow(M2[i], 2) + 2 * M4[i] * M2H[i] / pow(M2[i], 3) - M4[i] * E1[i] / pow(M2[i], 2)); });

    // 2nd correlation
    std::vector<double> M2_k_min;
    mc_error_analysis::BuildJackknife(mc_data_.M2_k_min, M2_k_min);
    mc_data_.corr_length_2nd.JackknifeAnalysis(M2_k_min.size(), [M2_k_min, M2, this](int i)
                                               { return sqrt(M2[i] / M2_k_min[i] - 1.0) / (2 * sin(M_PI / (double)L_)); });

    // magnetization phase
    std::vector<double> M_phi_1, M_phi_2, M_phi_4;
    mc_error_analysis::BuildJackknife(mc_data_.M_phi_1, M_phi_1);
    mc_error_analysis::BuildJackknife(mc_data_.M_phi_2, M_phi_2);
    mc_error_analysis::BuildJackknife(mc_data_.M_phi_4, M_phi_4);
    mc_data_.chi_m_phi.JackknifeAnalysis(M_phi_1.size(), [M_phi_1, M_phi_2, this](int i)
                                         { return (M_phi_2[i] - M_phi_1[i] * M_phi_1[i]); });
    mc_data_.U_m_phi.JackknifeAnalysis(M_phi_2.size(), [M_phi_2, M_phi_4, this](int i)
                                       { return 1 - 0.5 * M_phi_4[i] / (M_phi_2[i] * M_phi_2[i]); });

    std::vector<double> C1_1st, C2_1st;
    mc_error_analysis::BuildJackknife(mc_data_.C1_1st, C1_1st);
    mc_error_analysis::BuildJackknife(mc_data_.C2_1st, C2_1st);
    mc_data_.chi_C1st.JackknifeAnalysis(C1_1st.size(), [C1_1st, C2_1st, this](int i)
                                        { return C2_1st[i] - C1_1st[i] * C1_1st[i]; });

    std::vector<double> C1_2nd, C2_2nd;
    mc_error_analysis::BuildJackknife(mc_data_.C1_2nd, C1_2nd);
    mc_error_analysis::BuildJackknife(mc_data_.C2_2nd, C2_2nd);
    mc_data_.chi_C1st.JackknifeAnalysis(C1_2nd.size(), [C1_2nd, C2_2nd, this](int i)
                                        { return C2_2nd[i] - C1_2nd[i] * C1_2nd[i]; });

    mc_data_.Qc_ratio.JackknifeAnalysis(C1_1st.size(), [C1_1st, C1_2nd, this](int i)
                                        { return C1_2nd[i] / C1_1st[i]; });

    // vortex density
    std::vector<double> V1, V2;
    mc_error_analysis::BuildJackknife(mc_data_.V1, V1);
    mc_error_analysis::BuildJackknife(mc_data_.V2, V2);
    mc_data_.chi_V.JackknifeAnalysis(V1.size(), [V1, V2, this](int i)
                                     { return (V2[i] - V1[i] * V1[i]) * (double)Ns_; });

    // correlation ratio
    std::vector<double> gs1, gs2;
    mc_error_analysis::BuildJackknife(mc_data_.gs1, gs1);
    mc_error_analysis::BuildJackknife(mc_data_.gs2, gs2);
    mc_data_.Qs.JackknifeAnalysis(gs1.size(), [gs1, gs2, this](int i)
                                  { return gs2[i] / gs1[i]; });
}

double MCSimulation::ComputeEnergy()
{
    double E = 0.0;
    for (unsigned int site_i = 0; site_i < Ns_; site_i++)
    {
        int xi = lattice_pt_[site_i][0];
        int yi = lattice_pt_[site_i][1];

        // total energy of nearest neighbor (clock ordered bond 0~3)
        for (unsigned int b = 0; b < 4; b++)
        {
            int dx = nb_dr_[clock_order_[b]][0];
            int dy = nb_dr_[clock_order_[b]][1];

            int xj = mod(xi + dx, L_);
            int yj = mod(yi + dy, L_);
            int site_j = GetSpinIndex(xj, yj);

            E += -nb_J_[clock_order_[b]] * dot(spin_[site_i], spin_[site_j]);
        }
    }
    E /= 2.0 * (double)Ns_;
    return E;
}