#include "mc.hpp"

#include <vector>
#include <queue>

int MCSimulation::ClusterUpdateWolffEBMCVer2()
{
    int idx = (int)floor(rng_.doub() * Ns_);

    // list of clusters sites
    int head = idx;
    int tail = idx;

    // reflect vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType ref_vec({cos(theta), sin(theta)});

    int current_site = head;

    while (true)
    {
        int site_i = current_site;
        is_cluster_[site_i] = true;

        // clock
        unsigned int n_box = clock_order_.size();
        unsigned int i_acc = 0;
        int complexity = 0;
        while (true)
        {
            // compute bound activation probability \hat{h}_{i+1}
            // int b_idx = clock_order_[i_acc];
            // double rho = 1.0 - exp(-2 * beta_ * nb_J_[b_idx]);
            double rho = clock_rho_[i_acc];

            // compute next i_acc
            if (rho > 0)
            {
                double ratio = log(1.0 - rng_.doub()) / log(1 - rho);

                if (ratio < n_box) // prevent i_rej overflow
                    i_acc = i_acc + floor(1 + ratio);
                else
                    i_acc = n_box + 1;
            }
            else
            {
                // rho = 1, then all later bonds will not reject
                i_acc = n_box + 1;
            }

            if (i_acc <= n_box)
            {
                // compute bound activation probability \hat{h}_j
                // int b_idx = clock_order_[i_acc - 1];
                // double hat = 1.0 - exp(-2 * beta_ * nb_J_[b_idx]);
                double hat = clock_rho_[i_acc - 1];

                double u = rng_.doub();
                if (u < (hat) / (rho))
                {
                    complexity++;
                    int b_idx = clock_order_[i_acc - 1];

                    int xi = lattice_pt_[site_i][0];
                    int yi = lattice_pt_[site_i][1];
                    int dx = nb_dr_[b_idx][0];
                    int dy = nb_dr_[b_idx][1];

                    int site_j = GetSpinIndex(mod(xi + dx, L_), mod(yi + dy, L_));

                    if (is_cluster_[site_j] == false)
                    {
                        double projection = dot(ref_vec, spin_[site_i]) * dot(ref_vec, spin_[site_j]);
                        double prob = 1 - exp(-2 * beta_ * nb_J_[b_idx] * projection);
                        double p_acc = prob / hat;

                        double r = rng_.doub();
                        if (r < p_acc)
                        {
                            is_cluster_[site_j] = true;

                            // append the site to the tail of the list
                            cluster_next_[tail] = site_j;
                            tail = site_j;
                        }
                    }
                }
            }

            if (i_acc >= n_box)
            {
                break;
            }
        }
        complexity_ << complexity;

        // go to the next site in the cluster list
        if (current_site == tail)
            break;
        else
            current_site = cluster_next_[current_site];
    }

    int cluster_size = 0;
    current_site = head;
    while (true)
    {
        spin_[current_site] -= 2 * dot(spin_[current_site], ref_vec) * ref_vec;
        spin_[current_site] /= spin_[current_site].norm();

        is_cluster_[current_site] = false;
        cluster_size++;
        if (current_site == tail)
            break;
        else
        {
            int next_site = cluster_next_[current_site];
            cluster_next_[current_site] = -1;
            current_site = next_site;
        }
    }

    return cluster_size;
}