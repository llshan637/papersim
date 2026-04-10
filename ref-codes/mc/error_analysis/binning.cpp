#include "binning.hpp"

#include <iostream>
#include <iomanip>

namespace mc_error_analysis
{
    Binning::Binning(size_t max_block)
        : name_(""),
          description_(""),
          bin_(max_block, 0),
          N_bin_used_(0),
          bin_length_(1),
          temp_bin_sum_(0),
          temp_bin_count_(0),
          sum_(0),
          sum2_(0),
          count_(0),
          is_analyzed_(false)
    {
    }

    void Binning::Reset(size_t max_block)
    {
        bin_.resize(max_block, 0);

        N_bin_used_ = 0;
        bin_length_ = 1;

        temp_bin_sum_ = 0;
        temp_bin_count_ = 0;

        sum_ = 0;
        sum2_ = 0;
        count_ = 0;

        is_analyzed_ = false;

        mean_ = 0.0;
        var_ = 0.0;
        err_ = 0.0;
        tau_ = 0.0;

        bin_var_ = 0.0;
        bin_cor_ = 0.0;
    }

    void Binning::CompressDataBins(void)
    {
        if (N_bin_used_ % 2 == 1)
        {
            // move the last block to temp block
            temp_bin_sum_ += bin_[N_bin_used_ - 1] * bin_length_;
            temp_bin_count_ += bin_length_;
        }

        // compress bin
        N_bin_used_ = floor(N_bin_used_ / 2);
        for (size_t blk_idx = 0; blk_idx < N_bin_used_; blk_idx++)
            bin_[blk_idx] = 0.5 * (bin_[2 * blk_idx] + bin_[2 * blk_idx + 1]);
        bin_length_ *= 2;
    }

    void Binning::Analyze()
    {
        // unbinning statistics
        mean_ = sum_ / (double)count_;
        var_ = (sum2_ - sum_ * sum_ / (double)count_) / ((double)count_ - 1);

        // analyze bin data
        long double delta_p, delta_n;
        long double bin_mean, bin_cov;
        long double weight; // weight[i] = bin_length[i] / count
        long double v1, v2; // v1 = sum of weight[i], v2 = sum of weight[i]^2

        weight = (long double)(bin_length_) / (long double)count_;
        bin_mean = 0;
        for (size_t i = 0; i < N_bin_used_; i++)
        {
            bin_mean += bin_[i] * weight;
        }

        if (temp_bin_count_ > 0)
        {
            bin_mean += temp_bin_sum_ / (long double)count_;
        }

        delta_n = bin_[0] - bin_mean;
        bin_var_ = weight * delta_n * delta_n;
        v1 = weight;
        v2 = weight * weight;

        bin_cov = 0;
        for (size_t i = 1; i < N_bin_used_; i++)
        {
            delta_p = bin_[i - 1] - bin_mean;
            delta_n = bin_[i] - bin_mean;

            bin_cov += weight * delta_n * delta_p;
            bin_var_ += weight * delta_n * delta_n;

            v1 += weight;
            v2 += weight * weight;
        }

        // collect leftover data in the temp bin data
        if (temp_bin_count_ > 0)
        {
            weight = double(temp_bin_count_) / count_;

            delta_p = bin_[N_bin_used_ - 1] - bin_mean;
            delta_n = temp_bin_sum_ / temp_bin_count_ - bin_mean;

            bin_cov += weight * delta_n * delta_p;
            bin_var_ += weight * delta_n * delta_n;

            v1 += weight;
            v2 += weight * weight;
        }

        // output
        if (bin_var_ > 1e-14)
            bin_cor_ = bin_cov / bin_var_;
        else
            bin_cor_ = 1e99;

        if (bin_cov == 0)
            bin_cor_ = 0;

        // be careful with coefficients
        double N_effect = v1 * v1 / v2;
        // std::cout << N_effect << std::endl;
        double average_bin_length = (v2 / v1 * count_);

        bin_var_ /= 1. - 1. / N_effect;

        err_ = sqrt(bin_var_ / N_effect);
        // std::cout << err_ << std::endl;
        tau_ = 0.5 * (average_bin_length * bin_var_ / var_);

        is_analyzed_ = true;
    }

    void Binning::PrintFullStatistics(std::ostream &os)
    {
        os << "! " << name() << "\n";
        os << "# " << description() << "\n";
        os << std::fixed << std::setprecision(15);
        os << Mean() << '\t';
        os << Variance() << '\t';
        os << Error() << '\t';
        os << Correlation() << '\t';
        os << Tau() << '\n';
    }
}