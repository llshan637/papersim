#pragma once

#include <iostream>
#include <fstream>
#include <ostream>
#include <vector>
#include <array>
#include <string>
#include <list>
#include <queue>

#include "mc_data.hpp"
#include "mc_param.hpp"
#include "../misc/vec.hpp"
#include "../misc/rng/rng.hpp"
#include "../misc/util.hpp"
#include "../misc/union_find.hpp"
#include "../misc/histogram.hpp"

const int DIM = 2;
const int SPIN_DIM = 2;

using SpinType = Vec<SPIN_DIM>;

// long-range 2D xy model
class MCSimulation
{
public:
    explicit MCSimulation(const MonteCarloParameter &params);
    // ~MCSimulation();

    // run simulation
    void Run();

    void PrintData(const std::string &filename, bool print_header = true, bool print_parameter = true);
    void AddData(const std::string &filename, bool print_header = false, bool print_parameter = true);
    void PrintCorrelation(const std::string &filename);

    // void PrintParameters(std::ostream &os = std::cout);
    // void SaveParameters(const std::string &filename);

    void PrintSpin(const std::string &filename);
    void PrintLattice(std::ostream &os = std::cout);

    // void Save(const std::string &filename);
    // void Load(const std::string &filename);

private:
    // initialization
    void Init();
    void InitRandSpin();
    void InitLattice();
    void InitBonds();
    void InitBonds_ver2();
    void InitClock();

    // monte carlo step
    void Update()
    {
        switch (update_type_)
        {
        case 0:
            UpdateMetropolis();
            break;

        case 1:
            UpdateMetropolis_Clock();
            break;

        case 2:
            ClusterUpdateSwendsenWang_Clock();
            break;

        case 3:
            ClusterUpdateSwendsenWang_Clock_ver2();
            break;

        case 4:
            ClusterUpdateSwendsenWang_Clock_site_order();
            break;
            
        case 5:
            ClusterUpdateSwendsenWang_Clock_BFS();
            break;
        
        case 6:
            ClusterUpdateSwendsenWang_Clock_BFS_with_UF();

        default:
            break;
        }
    }

    void Measure();

    // local update
    void UpdateMetropolis();

    void UpdateMetropolis_Clock();

    // cluster update using Swendsen-Wang update
    void ClusterUpdateSwendsenWang();
    void ClusterUpdateSwendsenWang_Clock();
    void ClusterUpdateSwendsenWang_Clock_ver2();
    void ClusterUpdateSwendsenWang_Clock_site_order();
    void ClusterUpdateSwendsenWang_Clock_BFS();
    void ClusterUpdateSwendsenWang_Clock_BFS_with_UF();

    // wolff algorithm
    int ClusterUpdateWolffEBMCVer2();

    // measurements
    double ComputeEnergy();
    void ComputeEnergyAndMagnetization();
    void ComputeCluster();
    void ComputeVortex();
    void ComputeCorrelation();
    void ComputeComposite();
    void ComputeSublatticeMagnetization();

    void FormatData(std::ostream &os, bool print_header = true, bool print_parameter = true);

    // get spin index from lattice point
    int GetSpinIndex(int x, int y) const
    {
        return y * L_ + x;
    }

    // get bond index from site index
    int GetBondIndex(int site_i, int site_j) const
    {
        return site_i * Ns_ + site_j;
    }

    // the bond type is defined by the displacement between two sites.
    int GetBondType(int dx, int dy) const
    {
        return mod(dy, L_) * L_ + mod(dx, L_);
    }

    int GetSiteIndexFromBond(int site_i, int bond_type) const
    {
        int xi = lattice_pt_[site_i][0];
        int yi = lattice_pt_[site_i][1];
        int dx = nb_dr_[bond_type][0];
        int dy = nb_dr_[bond_type][1];
        return GetSpinIndex(mod(xi + dx, L_), mod(yi + dy, L_));
    }

    double AngleDifference(int site_i, int site_j)
    {
        // Calculate the angle in radians
        double angle1 = atan2(spin_[site_i][1], spin_[site_i][0]);
        double angle2 = atan2(spin_[site_j][1], spin_[site_j][0]);
        double deltaij = angle1 - angle2;

        // Adjust the angle to be in the range (-π, π]
        while (deltaij <= -M_PI)
        {
            deltaij += 2 * M_PI;
        }
        while (deltaij > M_PI)
        {
            deltaij -= 2 * M_PI;
        }

        return deltaij;
    }

private:
    // ===========================================================
    // Parameters

    // simulation parameters
    Info id; // id of the simulation

    // system parameters
    unsigned int L_; // system size
    double T_;       // temperature

    // model parameters
    double J_;     // long-range coupling strength
    double sigma_; // long-range exponent

    // monte carlo parameters
    unsigned int n_sample_;  // number of monte carlo sampling steps
    unsigned int n_thermal_; // number of thermalization steps
    unsigned int n_sweep_;   // number of sweeps between measurements
    unsigned int n_print_;   // number of updates per print
    unsigned int n_save_;    // number of updates per save

    int update_type_;

    // rng
    size_t seed_;                // random number seed
    rng::RandomNumGen_Deng rng_; // random number generator

    // ===========================================================
    // system variables
    double beta_;              // inverse temperature
    unsigned int Ns_;          // number of sites
    unsigned int Nb_;          // number of bond
    unsigned int N_bond_type_; // number of bond types

    std::vector<std::array<int, DIM>> lattice_pt_; // lattice coordinates
    std::vector<std::array<int, DIM>> nb_dr_;      // displacements of bond
    std::vector<double> nb_R_;                     // length of bond
    std::vector<double> nb_J_;                     // long range interaction of bond
    std::vector<double> cos_k_min_x_;              // cos k_min times lattice_pt_[i][0]
    std::vector<double> sin_k_min_x_;              // sin k_min times lattice_pt_[i][0]

    // spin
    std::vector<SpinType> spin_; // spin

    // Swendsen-Wang
    UnionFind clusters_;
    std::vector<int> cluster_flip_tag_;

    // Wolff
    std::vector<bool> is_cluster_;  // if a site is already included in the cluster
    std::vector<int> cluster_next_; // index of the next site in the cluster

    // EBMC
    std::vector<int> clock_order_;  // bond order of ebmc algorithm
    std::vector<double> clock_rho_; // bound activation probability of bonds

    // monte carlo data
    MCData mc_data_;

    // computational complexity
    mc_error_analysis::Binning complexity_;

    // simple correlation function
    unsigned int n_corr_;
    std::vector<mc_error_analysis::Binning> correlation_; // correlation function

    // histogram
    histogram::Histogram cluster_hist_;
    histogram::Histogram m_hist_;

    // time of update
    double update_time_;
};