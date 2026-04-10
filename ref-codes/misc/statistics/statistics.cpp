/*
 * Copyright (c) 2022 by Zhijie Fan, All Rights Reserved.
 */
#include "statistics.hpp"

namespace statistics
{
    // Compute the mean of a dataset using recurrence relation
    // mean_(n) = mean(n-1) + (data[n] - mean(n-1)) / (n+1)
    double Mean(const double data[], const size_t size)
    {
        long double mean = 0;

        for (size_t i = 0; i < size; i++)
            mean += (data[i] - mean) / (i + 1.0);

        return mean;
    }

    // Compute the population variance of a dataset
    double Variance(const double data[], const size_t size)
    {
        double long variance = 0;
        double mean = Mean(data, size);

        for (size_t i = 0; i < size; i++)
        {
            const long double delta_n = data[i] - mean;
            variance += (delta_n * delta_n - variance) / (i + 1.0);
        }

        return variance;
    }

    // Compute sample variance of a dataset
    double SampleVariance(const double data[], const size_t size)
    {
        return Variance(data, size) * ((double)size / (double)(size - 1.0));
    }

    // Compute unbiased sample variance using corrected two-pass algorithm to deal with cancellation problem
    double SampleVariance_CorrectedTwoPass(const double data[], const size_t size)
    {
        long double mean;
        long double sum_var, sum_dev;

        sum_dev = 0;
        sum_var = 0;
        mean = Mean(data, size);

        for (size_t i = 0; i < size; i++)
        {
            const long double delta_n = data[i] - mean;
            sum_dev += delta_n;
            sum_var += delta_n * delta_n;
        }

        return (sum_var - sum_dev * sum_dev / (double)size) / (double)(size - 1.0);
    }

    // Compute the population standard deviation
    double StandardDeviation(const double data[], const size_t size)
    {
        return sqrt(Variance(data, size));
    }

    // Compute unbiased sample standard deviation
    double SampleStandardDeviation(const double data[], const size_t size)
    {
        return StandardDeviation(data, size) * ((double)size / (double)(size - 1.0));
    }

    // Compute the population covariance of two series of data
    double Covariance(const double data_x[], const double data_y[], const size_t size)
    {
        long double covariance = 0;

        const long double mean_x = Mean(data_x, size);
        const long double mean_y = Mean(data_y, size);

        for (size_t i = 0; i < size; i++)
        {
            const long double delta_x_n = data_x[i] - mean_x;
            const long double delta_y_n = data_y[i] - mean_y;

            covariance += (delta_x_n * delta_y_n - covariance) / (i + 1.0);
        }

        return covariance;
    }

    // Compute the population covariance of two series of data
    double Covariance_OnePass(const double data_x[], const double data_y[], const size_t size)
    {
        long double mean_x, mean_y;
        long double covariance = 0;

        mean_x = data_x[0];
        mean_y = data_y[0];

        for (size_t i = 1; i < size; i++)
        {
            const long double delta_x_n = data_x[i] - mean_x;
            const long double delta_y_n = data_y[i] - mean_y;

            covariance += delta_x_n * delta_y_n * (i / (i + 1.0));

            mean_x += delta_x_n / (i + 1.0);
            mean_y += delta_y_n / (i + 1.0);
        }

        return covariance / (double)size;
    }

    // Compute the sample covariance of two series of data
    double SampleCovariance(const double data_x[], const double data_y[], const size_t size)
    {
        return Covariance(data_x, data_y, size) * ((double)size / (double)(size - 1.0));
    }

    // Compute the sample covariance of two series of data
    double SampleCovariance_OnePass(const double data_x[], const double data_y[], const size_t size)
    {
        return Covariance_OnePass(data_x, data_y, size) * ((double)size / (double)(size - 1.0));
    }

    // Compute correlation of two dataset
    double Correlation_Straightforward(const double data_x[], const double data_y[], const size_t size)
    {
        const double sigma_x = Variance(data_x, size);
        const double sigma_y = Variance(data_y, size);
        const double cov_xy = Covariance(data_x, data_y, size);

        return cov_xy / sqrt(sigma_x * sigma_y);
    }

    // Compute correlation of two dataset in one pass
    double Correlation(const double data_x[], const double data_y[], const size_t size)
    {
        long double n_ratio;
        long double delta_x_n, delta_y_n;
        long double mean_x, mean_y;
        long double sigma2_x, sigma2_y;
        long double covariance;

        covariance = 0;

        sigma2_x = 0;
        sigma2_y = 0;

        mean_x = data_x[0];
        mean_y = data_y[0];

        for (size_t i = 1; i < size; i++)
        {
            n_ratio = (double)i / (i + 1.0);

            delta_x_n = data_x[i] - mean_x;
            delta_y_n = data_y[i] - mean_y;

            sigma2_x += delta_x_n * delta_x_n * n_ratio;
            sigma2_y += delta_y_n * delta_y_n * n_ratio;

            covariance += delta_x_n * delta_y_n * n_ratio;

            mean_x += delta_x_n / (i + 1.0);
            mean_y += delta_y_n / (i + 1.0);
        }
        return covariance / sqrt(sigma2_x * sigma2_y);
    }

    // Compute lag-1 autocorrelation
    double AutocorrelationLag1(const double data[], const size_t size)
    {
        long double delta_p;
        long double delta_n;
        long double var;
        long double cov;

        long double mean = Mean(data, size);

        cov = 0;
        delta_n = data[0] - mean;
        var = delta_n * delta_n;

        for (size_t i = 1; i < size; i++)
        {
            delta_p = data[i - 1] - mean;
            delta_n = data[i] - mean;

            cov += (delta_n * delta_p - cov) / (i + 1.0);
            var += (delta_n * delta_n - var) / (i + 1.0);
        }

        return cov / var;
    }

    // ======================================================================
    // Block average method for autocorrelated data sample
    // ======================================================================
    // Error bar of block average method sqrt(var/N_block)
    double ErrorBlock(const double data_block[], const size_t N_block)
    {
        const double var = SampleVariance(data_block, N_block);
        return sqrt(var / N_block);
    }
}