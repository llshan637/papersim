#include "mc_param.hpp"

void LoadParameters(const File &filename, MonteCarloParameter &params)
{
    Config config_reader;
    try
    {
        config_reader.ReadFile(filename.c_str(), "=", "#");
        std::cout << "Reading parameters from " << filename << std::endl;
    }
    catch (const Config::File_not_found err)
    {
        std::cout << "Cannot find input file " << err.filename << '\n';
        std::cout << "Using default parameters\n"
                  << std::endl;
    }

    // simulation parameters
    params.id = config_reader.Read("id", std::string("LRXY"));

    // system parameter
    params.L = config_reader.Read("L", 10);
    // params.T = config_reader.Read("T", 0.5);
    double beta = config_reader.Read("beta", 1.0);
    params.T = 1.0 / beta;

    // model parameters
    params.J = config_reader.Read("J", 1.0);
    params.sigma = config_reader.Read("sigma", 1.875);

    // monte carlo parameters
    params.n_sample = config_reader.Read("n_sample", 1000000UL);
    params.n_thermal = config_reader.Read("n_thermal", params.n_sample / 10);
    params.n_sweep = config_reader.Read("n_sweep", 1);
    params.n_print = config_reader.Read("n_print", 10000);
    params.n_save = config_reader.Read("n_save", 100000);

    params.update_type = config_reader.Read("update_type", 0);

    // rng parameters
    params.seed = config_reader.Read("seed", 123454321ULL);
}