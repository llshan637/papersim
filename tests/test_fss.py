"""Tests for finite-size scaling analysis."""

import numpy as np
import pytest
from papersim.analysis.fss import crossing_point, power_law_fit, scaling_collapse, optimize_collapse


class TestCrossingPoint:
    """Test crossing-point detection from Binder-like curves."""

    def test_exact_crossing(self):
        """Two lines that cross at a known point."""
        T = np.linspace(1.0, 3.0, 50)
        # Line 1: y = T (rising)
        # Line 2: y = -T + 4 (falling)
        # Cross at T = 2.0, y = 2.0
        result = crossing_point([T, T], [T, -T + 4.0], [8, 16])
        assert abs(result["Tc"] - 2.0) < 0.01
        assert abs(result["Oc"] - 2.0) < 0.01

    def test_three_sizes(self):
        """Three curves with a common crossing region."""
        T = np.linspace(2.0, 2.5, 100)
        Tc = 2.269
        # Sigmoidal curves that all pass through ~0.61 at Tc
        obs = []
        for L in [8, 16, 32]:
            y = 0.61 + 0.3 * np.tanh((T - Tc) * L * 0.5)
            obs.append(y)
        result = crossing_point([T, T, T], obs, [8, 16, 32])
        assert abs(result["Tc"] - Tc) < 0.05
        assert len(result["pairs"]) == 3  # 3 choose 2 pairs

    def test_no_crossing(self):
        """Parallel curves should return error."""
        T = np.linspace(1.0, 3.0, 50)
        result = crossing_point([T, T], [T, T + 1.0], [8, 16])
        assert "error" in result

    def test_single_size_error(self):
        """Need >= 2 sizes."""
        T = np.linspace(1.0, 3.0, 50)
        result = crossing_point([T], [T], [8])
        assert "error" in result


class TestPowerLawFit:
    """Test power-law fitting O(L) ~ a * L^x."""

    def test_known_exponent(self):
        """Fit data with known exponent x = -1."""
        L = np.array([8, 16, 32, 64, 128])
        O = 5.0 * L ** (-1.0)
        result = power_law_fit(L.tolist(), O.tolist())
        assert abs(result["exponent"] - (-1.0)) < 0.01
        assert abs(result["amplitude"] - 5.0) < 0.1

    def test_positive_exponent(self):
        """Fit data with positive exponent x = 7/4."""
        L = np.array([4, 8, 16, 32])
        O = 0.1 * L ** 1.75
        result = power_law_fit(L.tolist(), O.tolist())
        assert abs(result["exponent"] - 1.75) < 0.01

    def test_with_errors(self):
        """Fit with error bars."""
        rng = np.random.default_rng(42)
        L = np.array([8, 16, 32, 64])
        O_exact = 2.0 * L ** (-0.5)
        noise = rng.normal(0, 0.01, size=len(L))
        O = O_exact + noise
        errors = np.full(len(L), 0.01)
        result = power_law_fit(L.tolist(), O.tolist(), errors.tolist())
        assert abs(result["exponent"] - (-0.5)) < 0.1

    def test_too_few_points(self):
        result = power_law_fit([8, 16], [1.0, 0.5])
        assert "error" in result


class TestScalingCollapse:
    """Test data collapse quality measure."""

    def test_perfect_collapse(self):
        """With correct Tc, nu, data should collapse perfectly."""
        Tc = 2.269
        nu = 1.0
        L_values = [8, 16, 32]
        T_arrays = []
        obs_arrays = []
        for L in L_values:
            T = np.linspace(2.0, 2.5, 50)
            # Universal function: f(x) = tanh(x) where x = (T - Tc) * L^(1/nu)
            x = (T - Tc) * L ** (1.0 / nu)
            O = np.tanh(x)
            T_arrays.append(T)
            obs_arrays.append(O)

        result = scaling_collapse(
            T_arrays, obs_arrays, L_values, Tc, nu, x_obs=0.0,
        )
        assert result["collapse_quality"] < 0.001

    def test_wrong_tc_poor_collapse(self):
        """With wrong Tc, collapse quality should be worse."""
        Tc = 2.269
        nu = 1.0
        L_values = [8, 16, 32]
        T_arrays = []
        obs_arrays = []
        for L in L_values:
            T = np.linspace(2.0, 2.5, 50)
            x = (T - Tc) * L ** (1.0 / nu)
            O = np.tanh(x)
            T_arrays.append(T)
            obs_arrays.append(O)

        good = scaling_collapse(T_arrays, obs_arrays, L_values, Tc, nu)
        bad = scaling_collapse(T_arrays, obs_arrays, L_values, Tc + 0.1, nu)
        assert bad["collapse_quality"] > good["collapse_quality"]


class TestOptimizeCollapse:
    """Test Tc/nu optimization via collapse quality."""

    def test_recovers_tc(self):
        """Should find Tc close to the true value."""
        Tc_true = 2.269
        nu_true = 1.0
        L_values = [8, 16, 32]
        T_arrays = []
        obs_arrays = []
        for L in L_values:
            T = np.linspace(2.0, 2.5, 50)
            x = (T - Tc_true) * L ** (1.0 / nu_true)
            O = np.tanh(x)
            T_arrays.append(T)
            obs_arrays.append(O)

        result = optimize_collapse(
            T_arrays, obs_arrays, L_values,
            Tc_range=(2.1, 2.4), nu_range=(0.5, 2.0),
        )
        assert abs(result["Tc_opt"] - Tc_true) < 0.02
        assert abs(result["nu_opt"] - nu_true) < 0.2
