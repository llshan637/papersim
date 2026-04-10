#include <vector>
#include <random>

class AliasMethod
{
public:
    AliasMethod(){};

    void InitAliasTable(const std::vector<double> &probabilities)
    {
        int n = probabilities.size();
        prob_.resize(n);
        alias_.resize(n);
        std::vector<int> small, large;
        for (int i = 0; i < n; ++i)
        {
            prob_[i] = n * probabilities[i];
            if (prob_[i] < 1.0)
            {
                small.push_back(i);
            }
            else
            {
                large.push_back(i);
            }
        }
        while (!small.empty() && !large.empty())
        {
            int l = small.back();
            small.pop_back();
            int g = large.back();
            large.pop_back();
            alias_[l] = g;
            prob_[g] = prob_[g] - (1.0 - prob_[l]);
            if (prob_[g] < 1.0)
            {
                small.push_back(g);
            }
            else
            {
                large.push_back(g);
            }
        }
        while (!large.empty())
        {
            prob_[large.back()] = 1.0;
            large.pop_back();
        }
        while (!small.empty())
        {
            prob_[small.back()] = 1.0;
            small.pop_back();
        }
    }

    int GetSample(double rng_1, double rng_2) const
    {
        int column = rng_1 * prob_.size();
        if (rng_2 < prob_[column])
            return column;
        else
            return alias_[column];
    }

    void PrintAliasTable(std::iostream &os) const
    {
        for (unsigned int i = 0; i < prob_.size(); ++i)
        {
            os << i << '\t' << prob_[i] << '\t' << 1 - prob_[i] << '\t' << alias_[i] << std::endl;
        }
        os << std::endl;
    }

private:
    std::vector<double> prob_;
    std::vector<int> alias_;
};
