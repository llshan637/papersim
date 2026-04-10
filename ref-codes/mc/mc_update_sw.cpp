#include "mc.hpp"

void MCSimulation::ClusterUpdateSwendsenWang()
{
    clusters_.Reset();

    // random reflection vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType ref_vec({cos(theta), sin(theta)});

    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        for (unsigned int b = 0; b < N_bond_type_; ++b)
        {
            int b_idx = clock_order_[b];

            int xi = lattice_pt_[site_i][0];
            int yi = lattice_pt_[site_i][1];
            int dx = nb_dr_[b_idx][0];
            int dy = nb_dr_[b_idx][1];

            unsigned int site_j = GetSpinIndex(mod(xi + dx, L_), mod(yi + dy, L_));

            if (site_j > site_i)
            {
                double projection = dot(ref_vec, spin_[site_i]) * dot(ref_vec, spin_[site_j]);
                double probability = 1.0 - exp(-2 * beta_ * nb_J_[b_idx] * projection);
                if (rng_.doub() < probability)
                {
                    clusters_.Union(site_i, site_j);
                }
            }
        }
    }

    std::vector<int> flip_tag(Ns_, -1); // -1 means not examined yet; 0 means not flip; 1 means flip
    // go through all sites
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        // find the root of the cluster
        int root = clusters_.Find(site_i);

        // if cluster root is not examined yet, assign 0 or 1 to the root
        if (flip_tag[root] == -1)
            flip_tag[root] = rng_.doub() < 0.5 ? 0 : 1;

        // flip the site based on the root
        if (flip_tag[root] == 1)
        {
            spin_[site_i] -= 2 * dot(spin_[site_i], ref_vec) * ref_vec;
        }
    }
}

void MCSimulation::ClusterUpdateSwendsenWang_Clock()
{
    clusters_.Reset();

    // propose a random projection vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType proj_vec({cos(theta), sin(theta)});

    int complexity = 0;

    // Go through all N-1 types of bonds in clock order
    for (unsigned int bond_type = 0; bond_type < N_bond_type_; ++bond_type)
    {
        int b_idx = clock_order_[bond_type]; // in this algorithm, clock order is not needed
        double rho = clock_rho_[bond_type];  // get the upper bound activation probability of this type of bond

        // go through all sites
        unsigned int n_box = Ns_;
        unsigned int next_activate_bond = 0;
        while (true)
        {
            // find next bond to activate using th
            if (rho > 0)
            {
                double ratio = log(1.0 - rng_.doub()) / log(1 - rho);

                if (ratio < n_box) // prevent i_rej overflow
                    next_activate_bond = next_activate_bond + floor(1 + ratio);
                else
                    next_activate_bond = n_box + 1;
            }
            else
            {
                // if rho = 0, then this type of bonds will not be activated
                next_activate_bond = n_box + 1;
            }

            if (next_activate_bond <= n_box)
            {
                int site_i = next_activate_bond - 1;
                int site_j = GetSiteIndexFromBond(site_i, b_idx);

                // consider the bond between i,j:
                // if site i and j are not in the same cluster
                // j > i so that the bond is not yet considered
                if ((clusters_.Find(site_i) != clusters_.Find(site_j)) && (site_j > site_i))
                {
                    complexity++;
                    double projection = dot(proj_vec, spin_[site_i]) * dot(proj_vec, spin_[site_j]);
                    double prob = 1 - exp(-2 * beta_ * nb_J_[b_idx] * projection);
                    double p_acc = prob / rho;

                    double r = rng_.doub();
                    if (r < p_acc)
                    {
                        clusters_.Union(site_i, site_j);
                    }
                }
            }

            if (next_activate_bond >= n_box)
            {
                break;
            }
        }
    }

    complexity_ << complexity;

    std::fill(cluster_flip_tag_.begin(), cluster_flip_tag_.end(), -1); // -1 means not examined yet; 0 means not flip; 1 means flip
    // go through all sites
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        // find the root of the cluster
        int root = clusters_.Find(site_i);

        // if cluster root is not examined yet, assign 0 or 1 to the root
        if (cluster_flip_tag_[root] == -1)
            cluster_flip_tag_[root] = rng_.doub() < 0.5 ? 0 : 1;

        // flip the site based on the root
        if (cluster_flip_tag_[root] == 1)
        {
            spin_[site_i] -= 2 * dot(spin_[site_i], proj_vec) * proj_vec;
            // normalize spin if the spin is flipped to avoid numerical instability
            spin_[site_i] /= spin_[site_i].norm();
        }
    }
}

// Dingyun Version 2
void MCSimulation::ClusterUpdateSwendsenWang_Clock_ver2()
{
    clusters_.Reset();

    // propose a random projection vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType proj_vec({cos(theta), sin(theta)});

    int complexity = 0;

    // Go through all N-1 types of bonds in clock order
    for (unsigned int bond_type = 0; bond_type < N_bond_type_; ++bond_type)
    {
        int b_idx = clock_order_[bond_type]; // in this algorithm, clock order is not needed
        double rho = clock_rho_[bond_type];  // get the upper bound activation probability of this type of bond

        // consider bond vectors pointing in the upper plane (dy >= 0) and with negative axis (dy = 0 and dx <= 0) removed
        if (nb_dr_[b_idx][1] < 0 || ((nb_dr_[b_idx][1] == 0 || nb_dr_[b_idx][1] == int((L_ + 1) / 2)) && nb_dr_[b_idx][0] < 0))
        {
            continue;
        }

        // go through all sites
        unsigned int n_box = Ns_;
        unsigned int next_activate_bond = 0;
        while (true)
        {
            if (rho > 0)
            {
                double ratio = log(1 - rng_.doub()) / log(1 - rho);
                // if (rand == 0)
                // {
                //     std::cout << "Warning: rand = 0" << std::endl;
                //     std::cout << "rand = " << rand << std::endl;
                //     std::cout << "bond_type = " << bond_type << std::endl;
                //     std::cout << "b_idx = " << b_idx << std::endl;
                //     std::cout << "nb_dr_[b_idx] = " << nb_dr_[b_idx][0] << '\t' << nb_dr_[b_idx][1] << std::endl;
                //     std::cout << "rho = " << rho << std::endl;
                //     std::cout << "next active bond = " << next_activate_bond << std::endl;
                //     std::cout << "n_box = " << n_box << std::endl;
                //     std::cout << "ratio = " << ratio << std::endl;
                //     std::cout << "new active bond = " << next_activate_bond + floor(1.0 + ratio) << std::endl;
                //     std::cout << "if continue" << (ratio < n_box) << std::endl;
                // }

                if (ratio < n_box) // prevent i_rej overflow
                    next_activate_bond = next_activate_bond + floor(1 + ratio);
                else
                    next_activate_bond = n_box + 1;
            }
            else
            {
                // if rho = 0, then this type of bonds will not be activated
                next_activate_bond = n_box + 1;
            }
            if (next_activate_bond <= n_box)
            {
                int site_i = next_activate_bond - 1;
                if (nb_dr_[b_idx][1] == 0 && nb_dr_[b_idx][0] == int((L_ + 1) / 2) && lattice_pt_[site_i][0] + 1 > int((L_ + 1) / 2))
                {
                    continue;
                }
                if (nb_dr_[b_idx][0] == 0 && nb_dr_[b_idx][1] == int((L_ + 1) / 2) && lattice_pt_[site_i][1] + 1 > int((L_ + 1) / 2))
                {
                    continue;
                }
                if (nb_dr_[b_idx][0] == int((L_ + 1) / 2) && nb_dr_[b_idx][1] == int((L_ + 1) / 2) && lattice_pt_[site_i][0] + 1 > int((L_ + 1) / 2))
                {
                    continue;
                }
                int site_j = GetSiteIndexFromBond(site_i, b_idx);
                // consider the bond between i,j:
                // if site i and j are not in the same cluster
                // store bond (i -> j and j <- i) in the future
                if ((clusters_.Find(site_i) != clusters_.Find(site_j)))
                {
                    complexity++;
                    double projection = dot(proj_vec, spin_[site_i]) * dot(proj_vec, spin_[site_j]);
                    double prob = 1 - exp(-2 * beta_ * nb_J_[b_idx] * projection);
                    double p_acc = prob / rho;

                    double r = rng_.doub();
                    if (r < p_acc)
                    {
                        clusters_.Union(site_i, site_j);
                    }
                }
            }

            if (next_activate_bond >= n_box)
            {
                break;
            }
        }
    }

    complexity_ << complexity;

    std::fill(cluster_flip_tag_.begin(), cluster_flip_tag_.end(), -1); // -1 means not examined yet; 0 means not flip; 1 means flip
    // go through all sites
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        // find the root of the cluster
        int root = clusters_.Find(site_i);

        // if cluster root is not examined yet, assign 0 or 1 to the root
        if (cluster_flip_tag_[root] == -1)
            cluster_flip_tag_[root] = rng_.doub() < 0.5 ? 0 : 1;

        // flip the site based on the root
        if (cluster_flip_tag_[root] == 1)
        {
            spin_[site_i] -= 2 * dot(spin_[site_i], proj_vec) * proj_vec;

            // normalize spin if the spin is flipped to avoid numerical instability
            spin_[site_i] /= spin_[site_i].norm();
        }
    }
}

void MCSimulation::ClusterUpdateSwendsenWang_Clock_site_order()
{
    clusters_.Reset();

    // random reflection vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType ref_vec({cos(theta), sin(theta)});

    int complexity = 0;
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        // clock
        unsigned int n_box = clock_order_.size();
        unsigned int i_acc = 0;
        while (true)
        {
            // compute bound activation probability \hat{h}_{i+1}
            double rho = clock_rho_[i_acc];

            // compute next i_acc
            if (rho > 0)
            {
                double ratio = log(1.0 - rng_.doub()) / log(1 - rho);

                if (ratio < n_box) // prevent i_rej overflow
                    i_acc = i_acc + floor(1.0 + ratio);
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
                double hat = clock_rho_[i_acc - 1];

                double u = rng_.doub();
                if (u < (hat / rho))
                {
                    int b_idx = clock_order_[i_acc - 1];
                    unsigned int site_j = GetSiteIndexFromBond(site_i, b_idx);

                    if (site_j > site_i)
                    {
                        complexity++;
                        double projection = dot(ref_vec, spin_[site_i]) * dot(ref_vec, spin_[site_j]);
                        double prob = 1 - exp(-2 * beta_ * nb_J_[b_idx] * projection);
                        double p_acc = prob / hat;

                        double r = rng_.doub();
                        if (r < p_acc)
                        {
                            clusters_.Union(site_i, site_j);
                        }
                    }
                }
            }

            if (i_acc >= n_box)
                break;
        }
    }

    complexity_ << complexity;

    std::fill(cluster_flip_tag_.begin(), cluster_flip_tag_.end(), -1); // -1 means not examined yet; 0 means not flip; 1 means flip
    // go through all sites
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        // find the root of the cluster
        int root = clusters_.Find(site_i);

        // if cluster root is not examined yet, assign 0 or 1 to the root
        if (cluster_flip_tag_[root] == -1)
            cluster_flip_tag_[root] = rng_.doub() < 0.5 ? 0 : 1;

        // flip the site based on the root
        if (cluster_flip_tag_[root] == 1)
        {
            spin_[site_i] -= 2 * dot(spin_[site_i], ref_vec) * ref_vec;

            // normalize spin if the spin is flipped to avoid numerical instability
            spin_[site_i] /= spin_[site_i].norm();
        }
    }
}

void MCSimulation::ClusterUpdateSwendsenWang_Clock_BFS()
{
    clusters_.Reset();
    std::fill(is_cluster_.begin(), is_cluster_.end(), false);

    // reflect vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType ref_vec({cos(theta), sin(theta)});

    for (unsigned int idx = 0; idx < Ns_; ++idx)
    {
        // skip if the site already in a cluster
        if (is_cluster_[idx] == true)
            continue;

        // growth cluster using wolff style
        // list of clusters sites
        int head = idx;
        int tail = idx;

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

        bool if_flip = rng_.doub() < 0.5;
        int cluster_size = 0;
        current_site = head;
        while (true)
        {
            if (if_flip)
            {
                spin_[current_site] -= 2 * dot(spin_[current_site], ref_vec) * ref_vec;
                spin_[current_site] /= spin_[current_site].norm();
            }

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
    }
}

void MCSimulation::ClusterUpdateSwendsenWang_Clock_BFS_with_UF()
{
    clusters_.Reset();
    std::fill(is_cluster_.begin(), is_cluster_.end(), false);
    std::fill(cluster_next_.begin(), cluster_next_.end(), -1);

    // reflect vector
    double theta = 2.0 * M_PI * rng_.doub();
    SpinType ref_vec({cos(theta), sin(theta)});

    for (unsigned int idx = 0; idx < Ns_; ++idx)
    {
        // skip if the site already in a cluster
        if (is_cluster_[idx] == true)
            continue;

        // growth cluster using wolff style
        // list of clusters sites
        int head = idx;
        int tail = idx;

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
                                clusters_.Union(site_i, site_j);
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
    }

    std::fill(cluster_flip_tag_.begin(), cluster_flip_tag_.end(), -1); // -1 means not examined yet; 0 means not flip; 1 means flip
    // go through all sites
    for (unsigned int site_i = 0; site_i < Ns_; ++site_i)
    {
        // find the root of the cluster
        int root = clusters_.Find(site_i);

        // if cluster root is not examined yet, assign 0 or 1 to the root
        if (cluster_flip_tag_[root] == -1)
            cluster_flip_tag_[root] = rng_.doub() < 0.5 ? 0 : 1;

        // flip the site based on the root
        if (cluster_flip_tag_[root] == 1)
        {
            spin_[site_i] -= 2 * dot(spin_[site_i], ref_vec) * ref_vec;

            // normalize spin if the spin is flipped to avoid numerical instability
            spin_[site_i] /= spin_[site_i].norm();
        }
    }
}