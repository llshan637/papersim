"""Core spin model observables (Numba JIT where applicable).

Observables for Ising/Potts/XY models:
  - Magnetization density m = |M| / N
  - Susceptibility chi = beta * N * (<m^2> - <|m|>^2)
  - Specific heat C_v = beta^2 * N * (<E^2> - <E>^2)
  - Binder cumulant U_4 = 1 - <m^4> / (3 * <m^2>^2)
"""

import numpy as np
from numba import njit


@njit(cache=True)
def ising_magnetization_density(spins):
    """m = |sum_i s_i| / N for Ising spins {-1, +1}."""
    M = np.int64(0)
    N = spins.shape[0]
    for i in range(N):
        M += spins[i]
    return abs(M) / N


@njit(cache=True)
def ising_staggered_magnetization(spins, sublattice):
    """Staggered magnetization: M_s = |sum_i (-1)^{sub_i} s_i| / N."""
    M = np.int64(0)
    N = spins.shape[0]
    for i in range(N):
        if sublattice[i] == 0:
            M += spins[i]
        else:
            M -= spins[i]
    return abs(M) / N


@njit(cache=True)
def ising_correlation(spins, site_i, site_j):
    """Two-point correlation <s_i * s_j> (single snapshot)."""
    return float(spins[site_i] * spins[site_j])


@njit(cache=True)
def structure_factor_ising(spins, positions, qx, qy):
    """S(q) = |sum_i s_i exp(i q . r_i)|^2 / N for Ising spins.

    qx, qy: wavevector components
    Returns real-valued S(q).
    """
    N = spins.shape[0]
    re_sum = 0.0
    im_sum = 0.0
    for i in range(N):
        phase = qx * positions[i, 0] + qy * positions[i, 1]
        re_sum += spins[i] * np.cos(phase)
        im_sum += spins[i] * np.sin(phase)
    return (re_sum * re_sum + im_sum * im_sum) / N


@njit(cache=True)
def xy_magnetization_density(angles):
    """m = |M| / N for XY spins, where M = sum_i (cos theta_i, sin theta_i)."""
    Mx = 0.0
    My = 0.0
    N = angles.shape[0]
    for i in range(N):
        Mx += np.cos(angles[i])
        My += np.sin(angles[i])
    return np.sqrt(Mx * Mx + My * My) / N


def binder_cumulant(m2_samples, m4_samples):
    """Binder cumulant U_4 = 1 - <m^4> / (3 * <m^2>^2).

    m2_samples: array of m^2 values from each measurement
    m4_samples: array of m^4 values from each measurement
    """
    m2_avg = np.mean(m2_samples)
    m4_avg = np.mean(m4_samples)
    if m2_avg == 0:
        return 0.0
    return 1.0 - m4_avg / (3.0 * m2_avg ** 2)


def susceptibility(m_samples, beta, N):
    """Magnetic susceptibility chi = beta * N * Var(|m|).

    m_samples: array of |m| values (magnetization density per sample)
    """
    return beta * N * np.var(m_samples)


def specific_heat(E_samples, beta, N):
    """Specific heat C_v = beta^2 / N * Var(E).

    E_samples: array of total energy values per sample
    """
    return (beta ** 2 / N) * np.var(E_samples)
