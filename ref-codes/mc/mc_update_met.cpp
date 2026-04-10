#include "mc.hpp"

void MCSimulation::UpdateMetropolis()
{
    for (unsigned int i = 0; i < Ns_; ++i)
    {
        int site_i = (int)floor(rng_.doub() * Ns_);

        double new_theta = 2.0 * M_PI * rng_.doub();
        SpinType new_spin({cos(new_theta), sin(new_theta)});
        SpinType dV = new_spin - spin_[site_i];

        double dE = 0;

        for (unsigned int b_ij = 0; b_ij < N_bond_type_; ++b_ij)
        {
            // Get site j
            int xi = lattice_pt_[site_i][0];
            int yi = lattice_pt_[site_i][1];
            int dx = nb_dr_[b_ij][0];
            int dy = nb_dr_[b_ij][1];
            int site_j = GetSpinIndex(mod(xi + dx, L_), mod(yi + dy, L_));

            dE += -nb_J_[b_ij] * dot(dV, spin_[site_j]);
        }

        if (rng_.doub() < exp(-beta_ * dE))
        {
            spin_[site_i] = new_spin;
        }
    }
}

void MCSimulation::UpdateMetropolis_Clock()
{
    for (unsigned int i = 0; i < Ns_; ++i)
    {
        // pick a random site
        int site_i = (int)floor(rng_.doub() * Ns_);

        // propose a new spin direction
        double new_theta = 2.0 * M_PI * rng_.doub();
        SpinType new_spin({cos(new_theta), sin(new_theta)});
        SpinType dV = new_spin - spin_[site_i];

        unsigned int n_box = clock_order_.size();
        unsigned int i_rej = 0;
        while (true)
        {
            double rho = clock_rho_[i_rej];
            // compute next i_rej
            if (rho > 0)
            {
                double ratio = log(1.0 - rng_.doub()) / log(1 - rho);

                if (ratio < n_box) // prevent i_rej overflow
                    i_rej = i_rej + floor(1.0 + ratio);
                else
                    i_rej = n_box + 1;
            }
            else
            {
                // rho = 1, then all later bonds will not reject
                i_rej = n_box + 1;
            }

            if (i_rej <= n_box)
            {
                // compute bound rejection probability \hat{h}_j
                double hat = clock_rho_[i_rej - 1];

                double u = rng_.doub();
                if (u < (hat) / (rho))
                {
                    int b_idx = clock_order_[i_rej - 1];
                    unsigned int site_j = GetSiteIndexFromBond(site_i, b_idx);
                    double projection = dot(dV, spin_[site_j]);
                    double prob = 1 - exp(beta_ * nb_J_[b_idx] * projection);
                    double p_acc = prob / hat;

                    double r = rng_.doub();
                    if (r < p_acc)
                    {
                        break;
                    }
                }
            }

            if (i_rej >= n_box)
            {
                spin_[site_i] = new_spin;
                break;
            }
        }
    }
}