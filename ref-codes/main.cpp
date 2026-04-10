#include "mc_param.hpp"
#include "mc.hpp"

int main(int argc, char const *argv[])
{
    MonteCarloParameter param;
    LoadParameters("param.ini", param);

    MCSimulation mc_sim(param);
    mc_sim.Run();
 }
