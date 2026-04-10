#pragma once

#include <vector>
#include <functional>

#include "binning.hpp"

namespace mc_error_analysis
{
    void BuildJackknife(Binning &data, std::vector<double> &jackknife);

    class Jackknife
    {
    public:
        Jackknife()
        {
            name_ = "";
            description_ = "";
            M_ = 0;
            mean_ = 0;
            err_ = 0;
        }

        void Init(const std::string &name = "",
                  const std::string &description = "")
        {
            name_ = name;
            description_ = description;
            Reset();
        }

        void Reset()
        {
            M_ = 0;
            mean_ = 0;
            err_ = 0;
        }

        void JackknifeAnalysis(size_t n_bin, std::function<double(int)> jack_bin)
        {
            M_ = n_bin - 1;

            long double U_avg = 0;
            for (size_t i = 1; i <= M_; i++)
                U_avg += jack_bin(i);
            U_avg /= M_;

            mean_ = jack_bin(0) - (double)(M_ - 1) * (U_avg - jack_bin(0));

            err_ = 0;
            for (size_t i = 1; i <= M_; i++)
            {
                err_ += (jack_bin(i) - U_avg) * (jack_bin(i) - U_avg);
            }
            err_ *= (M_ - 1) / (double)M_;
            err_ = sqrt(err_);
        }

        double Mean() const { return mean_; }
        double Error() const { return err_; }

        std::string name() const { return name_; }
        void SetName(const std::string &name) { name_ = name; }
        std::string description() const { return description_; }
        void SetDescription(const std::string &description) { description_ = description; }

    private:
        std::string name_;        // name of estimator
        std::string description_; // description of estimator

        size_t M_;
        double mean_;
        double err_;
    };
}