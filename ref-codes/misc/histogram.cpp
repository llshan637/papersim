#include "histogram.hpp"
#include "assert.h"

namespace histogram
{
    Histogram::Histogram(unsigned int num_bins, double lower_boundary, double upper_boundary)
    {
        Init(num_bins, lower_boundary, upper_boundary);
    }

    void Histogram::Init(unsigned int num_bins, double lower_boundary, double upper_boundary)
    {
        num_bins_ = num_bins;
        num_data_ = 0;

        assert(lower_boundary < upper_boundary);

        lower_boundary_ = lower_boundary;
        upper_boundary_ = upper_boundary;

        bins_.resize(num_bins + 1);
        histogram_.resize(num_bins);

        interval_size_ = (upper_boundary - lower_boundary) / (double)num_bins;

        for (unsigned int i = 0; i < num_bins; ++i)
        {
            bins_[i] = interval_size_ * i + lower_boundary;
            histogram_[i].first = bins_[i] + 0.5 * interval_size_;
            histogram_[i].second = 0;
        }
        bins_[num_bins] = upper_boundary;

        std::sort(bins_.begin(), bins_.end());
    }

    vec_dd Histogram::GetPDF()
    {
        vec_dd norm_hist(num_bins_);

        for (unsigned int i = 0; i < num_bins_; i++)
        {
            norm_hist[i].first = histogram_[i].first;
            norm_hist[i].second = histogram_[i].second / (num_data_ * interval_size_);
        }

        return norm_hist;
    }

    void Histogram::AddData(double input_data)
    {
        // bins_ is a sorted a vector
        // this returns a iterator to the first element that is larger than input_data;
        auto it = std::lower_bound(bins_.begin(), bins_.end(), input_data);

        if (it != bins_.end() && it != bins_.begin())
        {
            int interval_idx = it - bins_.begin() - 1;

            ++histogram_[interval_idx].second;
            ++num_data_;
        }
        else if (it == bins_.begin() && *it == *bins_.begin())
        {
            ++histogram_[0].second;
            ++num_data_;
        }
    }

    void Histogram::AddData(std::vector<double> &input_vec)
    {
        for (auto it = input_vec.begin(); it != input_vec.end(); ++it)
            AddData(*it);
    }

    void Histogram::Clear()
    {
        num_data_ = 0;
        for (auto it = histogram_.begin(); it != histogram_.end(); it++)
            it->second = 0;
    }

    void Histogram::Reset(unsigned int num_bins, double lower_boundary, double upper_boundary)
    {
        bins_.clear();
        histogram_.clear();
        Init(num_bins, lower_boundary, upper_boundary);
    }

    void Histogram::Save(std::string filename)
    {
        std::ofstream file;
        file.open(filename, std::ofstream::out);

        for (auto it = histogram_.begin(); it != histogram_.end(); ++it)
            file << it->first << '\t' << it->second << std::endl;

        file.close();
    }

    void Histogram::SavePDF(std::string filename)
    {
        std::ofstream file;
        file.open(filename, std::ofstream::out);

        for (auto it = histogram_.begin(); it != histogram_.end(); ++it)
            file << it->first << '\t' << it->second / (num_data_ * interval_size_) << std::endl;

        file.close();
    }
} // namespace histogram