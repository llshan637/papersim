#pragma once

#include <cstddef>
#include <vector>
#include <string>
#include <ostream>
#include <math.h>

#include "../misc/config/config.hpp"

typedef std::string Info;
typedef std::string File;
typedef std::string KeyWord;

// Input parameters of the monte carlo simulation
struct MonteCarloParameter
{
    // simulation parameters
    Info id; // id of the simulation

    // system parameter
    unsigned int L; // lattice size
    double T;       // temperature

    // model parameters
    double J;     // long range interaction
    double sigma; // long range interaction exponent

    // monte carlo parameters
    unsigned int n_sample;  // number of monte carlo sampling steps
    unsigned int n_thermal; // number of thermalization steps
    unsigned int n_sweep;   // number of sweeps between measurements
    unsigned int n_print;   // number of updates per print
    unsigned int n_save;    // number of updates per save

    int update_type; // type of update

    // rng parameters
    int64_t seed; // seed of random number generator
};

void LoadParameters(const File &filename, MonteCarloParameter &params);