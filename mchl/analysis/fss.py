"""Finite-size scaling (FSS) analysis for Monte Carlo simulation data.

Functions for extracting critical temperatures and exponents from
multi-size simulation results:
  - crossing_point: Binder cumulant / observable crossing -> Tc estimate
  - power_law_fit: O(L) ~ L^x at fixed T -> critical exponent
  - scaling_collapse: data collapse with (T - Tc) * L^(1/nu)
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar, curve_fit


def crossing_point(
    T_arrays: list[np.ndarray],
    obs_arrays: list[np.ndarray],
    L_values: list[int],
) -> dict:
    """Find the crossing point of observable curves at different system sizes.

    For Binder cumulants, the crossing of U4(T) curves for different L
    gives an estimate of Tc. Uses pairwise interpolation + root-finding.

    Args:
        T_arrays: Temperature arrays for each system size.
        obs_arrays: Observable values (e.g. Binder cumulant) for each size.
        L_values: System sizes corresponding to each array.

    Returns:
        dict with keys:
            Tc: estimated critical temperature (mean of pairwise crossings)
            Tc_err: spread of pairwise estimates (std)
            Oc: observable value at crossing
            pairs: list of (L1, L2, Tc_pair) for each pair
    """
    n = len(L_values)
    if n < 2:
        return {"error": "Need at least 2 system sizes for crossing analysis"}

    crossings = []
    obs_at_crossing = []

    for i in range(n):
        for j in range(i + 1, n):
            T_i, O_i = np.asarray(T_arrays[i]), np.asarray(obs_arrays[i])
            T_j, O_j = np.asarray(T_arrays[j]), np.asarray(obs_arrays[j])

            # Interpolate both curves onto a common fine grid
            T_lo = max(T_i.min(), T_j.min())
            T_hi = min(T_i.max(), T_j.max())
            if T_lo >= T_hi:
                continue

            T_fine = np.linspace(T_lo, T_hi, 2000)
            f_i = interp1d(T_i, O_i, kind="cubic", bounds_error=False, fill_value="extrapolate")
            f_j = interp1d(T_j, O_j, kind="cubic", bounds_error=False, fill_value="extrapolate")

            diff = f_i(T_fine) - f_j(T_fine)
            sign_changes = np.where(np.diff(np.sign(diff)))[0]

            if len(sign_changes) == 0:
                continue

            # Use the crossing closest to the midpoint (most likely the real one)
            mid_idx = len(T_fine) // 2
            best_sc = sign_changes[np.argmin(np.abs(sign_changes - mid_idx))]
            Tc_pair = T_fine[best_sc]
            Oc_pair = float(f_i(Tc_pair))

            crossings.append((L_values[i], L_values[j], float(Tc_pair)))
            obs_at_crossing.append(Oc_pair)

    if not crossings:
        return {"error": "No crossing found in the overlapping temperature range"}

    Tc_vals = np.array([c[2] for c in crossings])
    Oc_vals = np.array(obs_at_crossing)

    return {
        "Tc": float(np.mean(Tc_vals)),
        "Tc_err": float(np.std(Tc_vals)) if len(Tc_vals) > 1 else 0.0,
        "Oc": float(np.mean(Oc_vals)),
        "pairs": crossings,
    }


def power_law_fit(
    L_values: list[int],
    obs_values: list[float],
    obs_errors: list[float] | None = None,
) -> dict:
    """Fit observable vs. system size to a power law: O(L) ~ a * L^x.

    Useful for extracting critical exponents at T = Tc.

    Args:
        L_values: System sizes.
        obs_values: Observable values at each L (measured at fixed T).
        obs_errors: Optional error bars.

    Returns:
        dict with keys: exponent, exponent_err, amplitude, fit_quality (chi2/dof)
    """
    L = np.asarray(L_values, dtype=np.float64)
    O = np.asarray(obs_values, dtype=np.float64)

    if len(L) < 3:
        return {"error": "Need at least 3 system sizes for power-law fit"}

    # Log-linear fit: log(O) = log(a) + x * log(L)
    logL = np.log(L)
    logO = np.log(np.abs(O))

    if obs_errors is not None:
        sigma = np.asarray(obs_errors, dtype=np.float64)
        w = np.abs(O) / sigma  # weights for log-space fit
        w = np.where(w > 0, w, 1.0)
    else:
        w = np.ones_like(logL)

    def power_law(x, a, exponent):
        return a * x ** exponent

    try:
        if obs_errors is not None:
            popt, pcov = curve_fit(power_law, L, O, p0=[1.0, -1.0],
                                   sigma=sigma, absolute_sigma=True)
        else:
            popt, pcov = curve_fit(power_law, L, O, p0=[1.0, -1.0])

        a, x = popt
        perr = np.sqrt(np.diag(pcov))

        residuals = O - power_law(L, *popt)
        if obs_errors is not None:
            chi2 = np.sum((residuals / sigma) ** 2)
        else:
            chi2 = np.sum(residuals ** 2) / np.var(O) if np.var(O) > 0 else 0.0
        dof = max(len(L) - 2, 1)

        return {
            "exponent": float(x),
            "exponent_err": float(perr[1]),
            "amplitude": float(a),
            "amplitude_err": float(perr[0]),
            "chi2_per_dof": float(chi2 / dof),
        }
    except RuntimeError as e:
        return {"error": f"Fit failed: {e}"}


def scaling_collapse(
    T_arrays: list[np.ndarray],
    obs_arrays: list[np.ndarray],
    L_values: list[int],
    Tc: float,
    nu: float,
    x_obs: float = 0.0,
) -> dict:
    """Attempt data collapse: O * L^{x_obs} vs. (T - Tc) * L^{1/nu}.

    If the correct Tc, nu, and x_obs are used, data from all system sizes
    should collapse onto a single curve.

    Args:
        T_arrays: Temperature arrays for each system size.
        obs_arrays: Observable values for each system size.
        L_values: System sizes.
        Tc: Critical temperature.
        nu: Correlation length exponent.
        x_obs: Scaling dimension of the observable (0 for Binder cumulant).

    Returns:
        dict with:
            scaled_T: list of (T - Tc) * L^(1/nu) arrays
            scaled_O: list of O * L^x_obs arrays
            collapse_quality: residual scatter measure (lower = better)
    """
    n = len(L_values)
    scaled_T = []
    scaled_O = []

    for i in range(n):
        T = np.asarray(T_arrays[i])
        O = np.asarray(obs_arrays[i])
        L = float(L_values[i])

        st = (T - Tc) * L ** (1.0 / nu)
        so = O * L ** x_obs

        scaled_T.append(st.tolist())
        scaled_O.append(so.tolist())

    # Collapse quality: interpolate largest-L curve and measure scatter
    # of other curves around it.
    if n < 2:
        return {
            "scaled_T": scaled_T,
            "scaled_O": scaled_O,
            "collapse_quality": 0.0,
        }

    # Use the largest system size as reference
    ref_idx = int(np.argmax(L_values))
    ref_T = np.array(scaled_T[ref_idx])
    ref_O = np.array(scaled_O[ref_idx])

    sort_idx = np.argsort(ref_T)
    ref_T = ref_T[sort_idx]
    ref_O = ref_O[sort_idx]

    if len(ref_T) < 4:
        return {
            "scaled_T": scaled_T,
            "scaled_O": scaled_O,
            "collapse_quality": float("inf"),
        }

    f_ref = interp1d(ref_T, ref_O, kind="cubic", bounds_error=True)

    total_scatter = 0.0
    n_points = 0
    for i in range(n):
        if i == ref_idx:
            continue
        sT = np.array(scaled_T[i])
        sO = np.array(scaled_O[i])
        mask = (sT >= ref_T.min()) & (sT <= ref_T.max())
        if not np.any(mask):
            continue
        try:
            ref_vals = f_ref(sT[mask])
            total_scatter += float(np.sum((sO[mask] - ref_vals) ** 2))
            n_points += int(np.sum(mask))
        except ValueError:
            continue

    quality = total_scatter / n_points if n_points > 0 else float("inf")

    return {
        "scaled_T": scaled_T,
        "scaled_O": scaled_O,
        "collapse_quality": float(quality),
    }


def optimize_collapse(
    T_arrays: list[np.ndarray],
    obs_arrays: list[np.ndarray],
    L_values: list[int],
    Tc_range: tuple[float, float],
    nu_range: tuple[float, float] = (0.3, 3.0),
    x_obs: float = 0.0,
) -> dict:
    """Optimize Tc and nu to minimize collapse residual.

    Grid-searches over Tc and nu, scoring each by collapse_quality.

    Args:
        T_arrays, obs_arrays, L_values: simulation data.
        Tc_range: (Tc_min, Tc_max) search range.
        nu_range: (nu_min, nu_max) search range.
        x_obs: observable scaling dimension.

    Returns:
        dict with: Tc_opt, nu_opt, collapse_quality
    """
    Tc_grid = np.linspace(Tc_range[0], Tc_range[1], 50)
    nu_grid = np.linspace(nu_range[0], nu_range[1], 30)

    best_q = float("inf")
    best_Tc = Tc_grid[0]
    best_nu = nu_grid[0]

    for Tc in Tc_grid:
        for nu in nu_grid:
            result = scaling_collapse(T_arrays, obs_arrays, L_values, Tc, nu, x_obs)
            q = result["collapse_quality"]
            if q < best_q:
                best_q = q
                best_Tc = Tc
                best_nu = nu

    return {
        "Tc_opt": float(best_Tc),
        "nu_opt": float(best_nu),
        "collapse_quality": float(best_q),
    }
