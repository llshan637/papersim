#pragma once

#include <vector>
#include <string>
#include <ostream>
#include <stdexcept>
#include <math.h>

namespace mc_error_analysis
{
    // This class implements the full binning error analysis on the monte carlo data
    // The object stores a fixed number of data bins
    // If the data bins is full then the data bins are compressed.
    // There will be temporary data bins that are used to store data that is not yet in the data bins
    // The data bins can be accessed using the getBin method for further processing
    class Binning
    {
        static constexpr size_t kDefaultBlockNum = 256;

    public:
        Binning(size_t max_block = kDefaultBlockNum);

        void Init(const std::string &name = "",
                  const std::string &description = "",
                  size_t size = kDefaultBlockNum)
        {
            name_ = name;
            description_ = description;
            Reset(size);
        }

        void Reset(size_t max_block = kDefaultBlockNum);
        void Clear() { Reset(bin_.size()); }

        Binning &operator<<(const double &data);
        double operator[](int i) const { return bin_[i]; }

        std::string name() const { return name_; }
        void SetName(const std::string &name) { name_ = name; }
        std::string description() const { return description_; }
        void SetDescription(const std::string &description) { description_ = description; }

        // estimator interface
        double Mean();
        double Variance();
        double BinVariance();
        double Error();
        double Correlation();
        double Tau();

        void PrintFullStatistics(std::ostream &os);

        // return the number data stored
        size_t count() const { return count_; }
        // return the sum of measurements
        double sum() const { return sum_; }
        // return the sum of square of the measurements
        double sum2() const { return sum2_; }

        // return the max number of data block
        size_t capacity() const { return bin_.size(); }
        // return the current number of data blocks
        size_t size() const { return N_bin_used_; }
        // return the size of each data block
        size_t bin_length() const { return bin_length_; }

        // unfilled blocks
        double temp_bin() const { return temp_bin_sum_; }
        size_t temp_bin_length() const { return temp_bin_count_; }

    private:
        void CompressDataBins();
        void Analyze();

    private:
        std::string name_;        // name of estimator
        std::string description_; // description of estimator

        // data bins
        std::vector<double> bin_;
        size_t N_bin_used_;
        size_t bin_length_;

        // tmp bin
        double temp_bin_sum_;
        size_t temp_bin_count_;

        // basic statistics
        double sum_;
        double sum2_;
        size_t count_;

        bool is_analyzed_;

        double mean_; // mean
        double var_;  // variance
        double err_;  // error
        double tau_;  // autocorrelation time

        double bin_var_; // variance of data bins
        double bin_cor_; // autocorrelation of data bins
    };

    inline Binning &Binning::operator<<(const double &data)
    {
        is_analyzed_ = false;

        // add data
        sum_ += data;
        sum2_ += data * data;
        count_++;

        // Add data to temp bin
        temp_bin_sum_ += data;
        temp_bin_count_++;

        // ! Think about this part
        // if the temp data block is full
        if (temp_bin_count_ == bin_length_)
        {
            // move the temp bin to last data bin
            bin_[N_bin_used_] = temp_bin_sum_ / temp_bin_count_;
            N_bin_used_++;

            // reset temp bin
            temp_bin_sum_ = 0;
            temp_bin_count_ = 0;
        }

        // if all data blocks are filled then compress data bins
        if (N_bin_used_ == bin_.size())
        {
            CompressDataBins();
        }

        return (*this);
    }

    // return the mean value of data
    inline double Binning::Mean()
    {
        if (!is_analyzed_)
            Analyze();
        return mean_;
    }

    // return the sample variance of data
    inline double Binning::Variance()
    {
        if (!is_analyzed_)
            Analyze();
        return var_;
    }

    inline double Binning::BinVariance()
    {
        if (!is_analyzed_)
            Analyze();
        return bin_var_;
    }

    inline double Binning::Error()
    {
        if (!is_analyzed_)
            Analyze();
        return err_;
    }

    inline double Binning::Correlation()
    {
        if (!is_analyzed_)
            Analyze();
        return bin_cor_;
    }

    inline double Binning::Tau()
    {
        if (!is_analyzed_)
            Analyze();
        return tau_;
    }
}