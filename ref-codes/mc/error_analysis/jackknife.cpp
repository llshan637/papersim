#include "jackknife.hpp"

namespace mc_error_analysis
{
    void BuildJackknife(Binning &data, std::vector<double> &jackknife)
    {
        long double sum = 0;
        size_t sum_count = 0;
        jackknife.clear();

        for (unsigned int i = 0; i < data.size(); i++)
        {
            sum += data[i] * data.bin_length();
            sum_count += data.bin_length();
        }

        // collect the leftover data in the temp bin
        if (data.temp_bin_length() > 0)
        {
            sum += data.temp_bin();
            sum_count += data.temp_bin_length();
        }

        jackknife.push_back(sum / sum_count);

        // compute the jackknife bins
        for (unsigned int i = 0; i < data.size(); i++)
        {
            double leftout = (sum - data[i] * data.bin_length()) / (double)(sum_count - data.bin_length());
            jackknife.push_back(leftout);
        }

        if (data.temp_bin_length() > 0)
        {
            double leftout = (sum - data.temp_bin()) / (double)(sum_count - data.temp_bin_length());
            jackknife.push_back(leftout);
        }
    }

}