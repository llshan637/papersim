/*
 * Copyright (c) 2022 by Zhijie Fan, All Rights Reserved.
 */
#pragma once
#include <math.h>
#include <cstddef>
namespace statistics
{
    // Compute the mean of a dataset using recurrence relation
    // mean_(n) = mean(n-1) + (data[n] - mean(n-1)) / (n+1)
    double Mean(const double data[], const size_t size);

    // Compute the population variance of a dataset
    double Variance(const double data[], const size_t size);
    // Compute sample variance of a dataset
    double SampleVariance(const double data[], const size_t size);
    // Compute unbiased sample variance using corrected two-pass algorithm to deal with cancellation problem
    double SampleVariance_CorrectedTwoPass(const double data[], const size_t size);

    // Compute the population standard deviation
    double StandardDeviation(const double data[], const size_t size);
    // Compute unbiased sample standard deviation
    double SampleStandardDeviation(const double data[], const size_t size);

    // Compute the population covariance of two series of data
    double Covariance(const double data_x[], const double data_y[], const size_t size);
    // Compute the population covariance of two series of data
    double Covariance_OnePass(const double data_x[], const double data_y[], const size_t size);
    // Compute the sample covariance of two series of data
    double SampleCovariance(const double data_x[], const double data_y[], const size_t size);
    // Compute the sample covariance of two series of data
    double SampleCovariance_OnePass(const double data_x[], const double data_y[], const size_t size);

    // Compute correlation of two dataset in one pass
    double Correlation(const double data_x[], const double data_y[], const size_t size);
    // Compute correlation of two dataset directly using Cov(X,Y)/ (sigma_X*sigma_Y)
    double Correlation_Straightforward(const double data_x[], const double data_y[], const size_t size);

    // Compute lag-1 autocorrelation of dataset
    double AutocorrelationLag1(const double data[], const size_t size);

    // Error bar of block average method sqrt(var/N_block)
    double ErrorBlock(const double data_block[], const size_t N_block);
}