// A simple histogram calculator

#pragma once
#include <iostream>
#include <vector>
#include <string>
#include <utility>
#include <algorithm>
#include <fstream>

namespace histogram
{
    typedef std::vector<std::pair<double, double>> vec_dd;
    typedef std::vector<std::pair<double, unsigned long int>> vec_dl;

    class Histogram
    {
    private:
        unsigned int num_bins_;
        unsigned long int num_data_;

        double lower_boundary_;
        double upper_boundary_;

        double interval_size_;

        // Histogram is stored in a vector of pairs <middle point of the interval, value>
        vec_dl histogram_;
        std::vector<double> bins_; // num_bins+1, a sorted vector

        void Init(unsigned int num_bins, double lower_boundary, double upper_boundary);

    public:
        Histogram(unsigned int num_bins, double lower_boundary, double upper_boundary);

        void AddData(double input_data);
        void AddData(std::vector<double> &input_vec);

        unsigned long int inline GetNumData() { return num_data_; }
        double inline GetIntervalSize() { return interval_size_; }
        double inline GetLowerBoundary() { return lower_boundary_; }
        double inline GetUpperBoundary() { return upper_boundary_; }
        unsigned int inline GetNumBins() { return num_bins_; }
        vec_dl inline GetHistogram() { return histogram_; }

        vec_dd GetPDF();

        void Clear();
        void Reset(unsigned int num_bins, double lower_boundary, double upper_boundary);

        void inline Dump()
        {
            for (auto it = histogram_.begin(); it != histogram_.end(); ++it)
                std::cout << it->first << '\t' << it->second << std::endl;
        }

        void Save(std::string filename);
        void SavePDF(std::string filename);
    };

} // namespace histogram
