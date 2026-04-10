#include "mc.hpp"

#include <iostream>
#include <cmath>
#include <numeric>
#include <algorithm>

#include "timer.hpp"
#include "../misc/util.hpp"

MCSimulation::MCSimulation(const MonteCarloParameter &params)
    : L_(params.L),
      T_(params.T),
      J_(params.J),
      sigma_(params.sigma),
      n_sample_(params.n_sample),
      n_thermal_(params.n_thermal),
      n_sweep_(params.n_sweep),
      n_print_(params.n_print),
      n_save_(params.n_save),
      update_type_(params.update_type),
      seed_(params.seed),
      rng_(seed_),
      cluster_hist_(L_ * L_, 0, L_ * L_),
      m_hist_(100, 0, 1)
{
    beta_ = 1.0 / T_;
    Ns_ = L_ * L_;
    N_bond_type_ = Ns_ - 1;
    Nb_ = N_bond_type_ * Ns_;

    InitLattice();
    // InitBonds();
    InitBonds_ver2();
    InitClock();
    Init();
    clusters_.Init(Ns_);
    cluster_flip_tag_.resize(Ns_, -1);
    InitRandSpin();
}

void MCSimulation::InitLattice()
{
    // Init lattice sites
    lattice_pt_.resize(Ns_);
    spin_.resize(Ns_);
    for (unsigned int x = 0; x < L_; ++x)
        for (unsigned int y = 0; y < L_; ++y)
        {
            int idx = GetSpinIndex(x, y);

            lattice_pt_[idx][0] = x;
            lattice_pt_[idx][1] = y;

            spin_[idx] = SpinType({1, 0});

            // std::cout << "site=" << idx << '\t'
            //           << "coordinate=(" << lattice_pt_[idx][0] << "," << lattice_pt_[idx][1] << ")" << std::endl;
        }

    cos_k_min_x_.resize(L_);
    sin_k_min_x_.resize(L_);
    for (unsigned int x = 0; x < L_; ++x)
    {
        cos_k_min_x_[x] = cos(2 * M_PI / (double)L_ * x);
        sin_k_min_x_[x] = sin(2 * M_PI / (double)L_ * x);
    }
}

void MCSimulation::InitBonds()
{
    // Init bond
    nb_dr_.resize(N_bond_type_);
    nb_R_.resize(N_bond_type_);
    nb_J_.resize(N_bond_type_);

    double norm = 0;
    for (unsigned int i = 1; i < Ns_; ++i)
    {
        double r = 0;
        int dr[DIM];
        for (unsigned int s = 0; s < DIM; ++s)
        {
            dr[s] = lattice_pt_[i][s] - lattice_pt_[0][s];

            if (dr[s] > L_ / 2.0)
                dr[s] -= L_;
            else if (dr[s] < -(L_ / 2.0))
                dr[s] += L_;

            r += dr[s] * dr[s];
        }
        r = sqrt(r);

        int bond_type = GetBondType(dr[0], dr[1]) - 1;

        for (unsigned int s = 0; s < DIM; ++s)
            nb_dr_[bond_type][s] = dr[s];

        nb_R_[bond_type] = r;
        nb_J_[bond_type] = J_ / pow(r, (double)DIM + sigma_);
        norm += nb_J_[bond_type];
    }

    std::cout << "Total types of long-range bonds: " << N_bond_type_ << std::endl;
    // std::cout << "Sum of J(r), J_0 = " << norm << std::endl;
    // std::cout << "Normalize long-range interactions strength by " << 4.0 / norm << std::endl;
    double factor = 4.0 * J_ / norm;
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        nb_J_[i] *= factor;
    }

    double sum = 0;
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        sum += nb_J_[i];
    }

    std::cout << sum << std::endl;

    std::fstream f_J;
    f_J.open("bonds.dat", std::ios::out);
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        f_J << i << '\t' << nb_dr_[i][0] << '\t' << nb_dr_[i][1] << '\t' << nb_R_[i] << '\t' << nb_J_[i] << std::endl;
    }
    f_J.close();
}

void MCSimulation::InitBonds_ver2()
{
    // Init bonds
    std::cout << "Initialize long-range bonds with cutoff -(L-1)/2 <= dx, dy <= (L-1)/2" << std::endl;
    int dr_min = -int((L_ + 1) / 2) + 1; // considering an odd L_, we use int((L_+1)/2) instead of int(L_/2), same in later
    int dr_max = int(L_ / 2);

    std::cout << "Long-range interaction J = " << J_ << std::endl;
    std::cout << "sigma = " << sigma_ << std::endl;
    double norm = 0;
    for (int dy = dr_min; dy <= dr_max; dy++)
        for (int dx = dr_min; dx <= dr_max; dx++)
        {
            if (dx == 0 && dy == 0)
                continue;

            double r = sqrt(dx * dx + dy * dy);
            nb_dr_.push_back({dx, dy});
            nb_R_.push_back(r);

            double J = 1 / pow(r, (double)DIM + sigma_);
            // add J_sr to nearest neighbor bonds

            nb_J_.push_back(J);
            norm += nb_J_.back();
        }
    N_bond_type_ = nb_dr_.size();
    std::cout << "Total types of long-range bonds: " << N_bond_type_ << std::endl;
    // std::cout << "Sum of J(r), J_0 = " << norm << std::endl;
    // std::cout << "Normalize long-range interactions strength by " << 4.0 / norm << std::endl;
    double factor = 4.0 * J_ / norm;
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        nb_J_[i] *= factor;
    }

    double sum = 0;
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        sum += nb_J_[i];
    }

    std::cout << sum << std::endl;

    std::fstream f_J;
    f_J.open("bonds.dat", std::ios::out);
    for (unsigned int i = 0; i < N_bond_type_; ++i)
    {
        f_J << i << '\t' << nb_dr_[i][0] << '\t' << nb_dr_[i][1] << '\t' << nb_R_[i] << '\t' << nb_J_[i] << std::endl;
    }
    f_J.close();
}

void MCSimulation::InitClock()
{
    // ebmc algorithm parameters
    // sort the look-up table increasingly based on distance
    // or descreaing in J
    clock_order_.resize(N_bond_type_);
    std::iota(clock_order_.begin(), clock_order_.end(), 0);
    std::stable_sort(clock_order_.begin(), clock_order_.end(),
                     [this](size_t i1, size_t i2)
                     { return nb_R_[i1] < nb_R_[i2]; });

    clock_rho_.resize(N_bond_type_);
    for (unsigned int i = 0; i < N_bond_type_; ++i)
        clock_rho_[i] = 1 - exp(-2 * beta_ * nb_J_[clock_order_[i]]);

    std::fstream f_J;
    f_J.open("J_order.dat", std::ios::out);
    for (unsigned int j = 0; j < N_bond_type_; ++j)
    {
        int i = clock_order_[j];
        f_J << i << '\t' << nb_dr_[i][0] << '\t' << nb_dr_[i][1] << '\t' << nb_R_[i] << '\t' << nb_J_[i] << '\t' << clock_rho_[j] << std::endl;
    }
    f_J.close();
}

void MCSimulation::Init()
{
    std::cout << "Initializing Simulation..." << std::endl;

    // cluster algorithm variables
    is_cluster_.resize(Ns_, false);
    cluster_next_.resize(Ns_, -1);

    complexity_.Init("complexity", "complexity of clock");

    // init spin-spin correlation function
    n_corr_ = int(L_ / 2.0);
    correlation_.resize(n_corr_);

    std::cout << "Finish initialization\n"
              << std::endl;
}

void MCSimulation::InitRandSpin()
{
    for (unsigned int i = 0; i < Ns_; ++i)
    {
        double theta = 2.0 * M_PI * rng_.doub();
        spin_[i] = SpinType({cos(theta), sin(theta)});
    }
}

void MCSimulation::Run()
{
    std::cout << "Running simulation..." << std::endl;
    std::cout << "Long-range XY model with Clock SW update" << std::endl;

    std::cout << "Lattice size: " << L_ << " x " << L_ << std::endl;
    std::cout << "Temperature: " << T_ << std::endl;
    std::cout << "J: " << J_ << std::endl;
    std::cout << "Sigma: " << sigma_ << std::endl;
    std::cout << "Number of sample: " << n_sample_ << std::endl;
    std::cout << "Number of thermalization: " << n_thermal_ << std::endl;
    std::cout << "Number of sweep: " << n_sweep_ << std::endl;

    Timer mc_run_timer;
    mc_run_timer.start();
    std::cout << "Thermalizing..." << std::endl;
    std::fstream fs;
    fs.open("thermalization.dat", std::ios::out);
    // double avg_cluster_size = 0;
    // long total_wolff = 0;
    // int n_wolff_per_sweep = 50;
    for (unsigned int iter = 1; iter <= n_thermal_; ++iter)
    {
        // update
        for (unsigned int i = 0; i < n_sweep_; ++i)
        {
            // bool breakpoint = (iter == 1571) ? true : false;
            // ClusterUpdateSwendsenWang_Clock_TEST(breakpoint);
            Update();
        }

        // wolff
        // if (iter == n_thermal_ / 2)
        // {
        //     avg_cluster_size = 0;
        //     total_wolff = 0;
        // }
        // for (unsigned int i = 0; i < n_sweep_; ++i)
        //     for (int i = 0; i < n_wolff_per_sweep; i++)
        //     {
        //         avg_cluster_size += ClusterUpdateWolffEBMCVer2();
        //         total_wolff += 1;
        //     }
        // if (iter > n_thermal_ / 2)
        // {
        //     n_wolff_per_sweep = (double)Ns_ / (avg_cluster_size / total_wolff);
        // }

        fs << iter << '\t' << ComputeEnergy() << std::endl;

        if (iter % n_print_ == 0)
        {
            std::cout << "iter = " << iter << std::endl;
            // std::cout << "wolf per sweep = " << n_wolff_per_sweep << std::endl;
            std::cout << "Time = " << mc_run_timer.time_elapse() << " s" << std::endl;
        }
    }
    fs.close();
    std::cout << "Finish thermalization" << std::endl;
    std::cout << "Total thermalization time = " << mc_run_timer.time_elapse() << "s\n";

    // n_wolff_per_sweep = (double)Ns_ / avg_cluster_size;

    // std::cout << "Average cluster size = " << avg_cluster_size << std::endl;
    // std::cout << "Number of wolff per sweep = " << n_wolff_per_sweep << std::endl;

    double update_time = 0;
    double measurement_time = 0;
    update_time_ = 0;

    timer::SimpleTimer detailed_timer;
    mc_run_timer.start();
    std::cout << "Sampling..." << std::endl;
    unsigned long long iter = 1;
    while (true)
    {
        // update
        detailed_timer.start();
        for (unsigned int i = 0; i < n_sweep_; ++i)
        {
            Update();

            // wolff
            // for (int i = 0; i < n_wolff_per_sweep; i++)
            // {
            //     ClusterUpdateWolffEBMCVer2();
            // }
        }
        update_time += detailed_timer.time_elapse();
        update_time_ = update_time * 10000 / (double)(iter);

        detailed_timer.start();
        Measure();
        measurement_time += detailed_timer.time_elapse();

        if (iter % n_print_ == 0)
        {
            std::cout << "iter = " << iter << '\n';
            std::cout << "E1 = " << mc_data_.E1.Mean() << "+-" << mc_data_.E1.Error() << '\n';
            std::cout << "M1 = " << mc_data_.M1.Mean() << "+-" << mc_data_.M1.Error() << '\n';
            std::cout << "Complexity = " << complexity_.Mean() / Ns_ << '\n';

            std::cout << "Update Time = " << update_time << "s\n";
            std::cout << "Measurement Time = " << measurement_time << "s\n";
            std::cout << "Time per 10000 MCS = " << update_time * 10000 / (double)(iter) << "s\n";
            mc_run_timer.print("Total time", std::cout);
            std::cout << '\n'
                      << std::endl;
        }

        if (iter % n_save_ == 0)
        {
            PrintData("a.dat");
            PrintSpin("spin.dat");

            if (iter == n_save_)
                AddData("r.dat", true);
            else
                AddData("r.dat");

            // need a more efficient way to print data
            std::fstream fs;
            fs.open("obs.dat", std::ios::out);
            mc_data_.E1.PrintFullStatistics(fs);
            mc_data_.E2.PrintFullStatistics(fs);

            mc_data_.M1.PrintFullStatistics(fs);
            mc_data_.M2.PrintFullStatistics(fs);
            mc_data_.M4.PrintFullStatistics(fs);

            mc_data_.M1H.PrintFullStatistics(fs);
            mc_data_.M2H.PrintFullStatistics(fs);
            mc_data_.M4H.PrintFullStatistics(fs);

            mc_data_.M2_k_min.PrintFullStatistics(fs);
            fs.close();

            PrintCorrelation("corr.dat");

            cluster_hist_.SavePDF("cluster_hist.dat");
            m_hist_.SavePDF("m_hist.dat");
        }

        iter++;

        if (n_sample_ != 0 && iter > n_sample_)
            break;
    }
}