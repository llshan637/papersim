"""Error estimation: binning analysis, jackknife, autocorrelation.

Standard statistical tools for Monte Carlo simulation data.
"""

import numpy as np


def binning_analysis(data, max_bin_level=None):
    """Binning analysis to estimate the true statistical error.

    Doubles the bin size until the error plateaus, indicating
    that bins are large enough to be uncorrelated.

    Returns:
        bin_sizes: array of bin sizes tested
        errors: array of estimated standard errors at each level
        tau_int: estimated integrated autocorrelation time
    """
    N = len(data)
    if max_bin_level is None:
        max_bin_level = int(np.log2(N)) - 2
        if max_bin_level < 1:
            max_bin_level = 1

    bin_sizes = []
    errors = []
    naive_var = np.var(data) / N

    current = np.array(data, dtype=np.float64)
    for level in range(max_bin_level):
        n = len(current)
        if n < 4:
            break
        bin_sizes.append(2 ** level)
        errors.append(np.sqrt(np.var(current) / n))

        # Double bin size: average consecutive pairs
        n_pairs = n // 2
        current = (current[:2 * n_pairs:2] + current[1:2 * n_pairs:2]) / 2.0

    bin_sizes = np.array(bin_sizes)
    errors = np.array(errors)

    # Estimated tau_int from ratio of plateau error to naive error
    if naive_var > 0 and len(errors) > 0:
        tau_int = 0.5 * (errors[-1] ** 2 / (naive_var)) - 0.5
        tau_int = max(0.0, tau_int)
    else:
        tau_int = 0.0

    return bin_sizes, errors, tau_int


def jackknife(data, func=np.mean):
    """Jackknife resampling for error estimation of a derived quantity.

    data: 1D array of raw measurements
    func: function that computes the estimator from a dataset

    Returns (estimate, error).
    """
    N = len(data)
    full_estimate = func(data)

    # Leave-one-out estimates
    jk_estimates = np.empty(N)
    for i in range(N):
        subset = np.concatenate([data[:i], data[i + 1:]])
        jk_estimates[i] = func(subset)

    # Jackknife variance
    jk_var = (N - 1) / N * np.sum((jk_estimates - np.mean(jk_estimates)) ** 2)
    return full_estimate, np.sqrt(jk_var)


def bootstrap(data, func=np.mean, n_bootstrap=1000, seed=42):
    """Bootstrap resampling for error estimation.

    Returns (estimate, error).
    """
    rng = np.random.default_rng(seed)
    N = len(data)
    full_estimate = func(data)

    boot_estimates = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        sample = rng.choice(data, size=N, replace=True)
        boot_estimates[b] = func(sample)

    return full_estimate, np.std(boot_estimates)


def autocorrelation_time(data, max_lag=None):
    """Estimate integrated autocorrelation time from time series.

    Uses the standard method: sum the normalized autocorrelation function
    until it drops below noise level (Madras-Sokal windowing).

    Returns tau_int.
    """
    data = np.asarray(data, dtype=np.float64)
    N = len(data)
    mean = np.mean(data)
    var = np.var(data)
    if var == 0:
        return 0.0

    if max_lag is None:
        max_lag = N // 2

    # Normalized autocorrelation via FFT
    d = data - mean
    fft_d = np.fft.fft(d, n=2 * N)
    acf = np.fft.ifft(fft_d * np.conj(fft_d)).real[:N] / (var * N)

    # Integrate with Madras-Sokal automatic windowing
    tau_int = 0.5  # C(0) contribution
    for t in range(1, max_lag):
        tau_int += acf[t]
        # Sokal's windowing criterion: stop when t >= c * tau_int
        if t >= 6.0 * tau_int:
            break

    return tau_int
