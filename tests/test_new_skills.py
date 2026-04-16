"""Tests for the new skill modules: lattices, algorithms, observables, analysis."""

import numpy as np
import pytest

# ── Lattice tests ───────────────────────────────────────────────────────

class TestSquareLattice:

    def test_basic_construction(self):
        from papersim.lattice.square import build_square
        lat = build_square(4)
        assert lat.num_sites == 16
        assert lat.num_edges == 32
        assert lat.coordination == 4

    def test_all_sites_have_4_neighbors(self):
        from papersim.lattice.square import build_square
        lat = build_square(6)
        assert np.all(lat.num_neighbors == 4)

    def test_neighbor_reciprocity(self):
        from papersim.lattice.square import build_square
        lat = build_square(4)
        lat.validate()

    def test_checkerboard_sublattice(self):
        from papersim.lattice.square import build_square
        lat = build_square(4)
        # Sublattice should be checkerboard: (r+c)%2
        for r in range(4):
            for c in range(4):
                site = r * 4 + c
                assert lat.sublattice[site] == (r + c) % 2

    def test_pbc(self):
        from papersim.lattice.square import build_square
        L = 4
        lat = build_square(L)
        # Site (0,0) should have left neighbor at (0,L-1) and down at (L-1,0)
        site = 0
        nbrs = set(lat.neighbors[site, :lat.num_neighbors[site]])
        assert L - 1 in nbrs  # right wraps or left wraps
        assert (L - 1) * L in nbrs  # up wraps or down wraps

    def test_sizes(self):
        from papersim.lattice.square import build_square
        for L in [2, 4, 8, 16]:
            lat = build_square(L)
            assert lat.num_sites == L * L
            assert lat.num_edges == 2 * L * L


class TestTriangularLattice:

    def test_basic_construction(self):
        from papersim.lattice.triangular import build_triangular
        lat = build_triangular(4)
        assert lat.num_sites == 16
        assert lat.num_edges == 48
        assert lat.coordination == 6

    def test_all_sites_have_6_neighbors(self):
        from papersim.lattice.triangular import build_triangular
        lat = build_triangular(4)
        assert np.all(lat.num_neighbors == 6)

    def test_neighbor_reciprocity(self):
        from papersim.lattice.triangular import build_triangular
        lat = build_triangular(4)
        lat.validate()

    def test_requires_even_L(self):
        from papersim.lattice.triangular import build_triangular
        with pytest.raises(ValueError):
            build_triangular(3)


# ── Algorithm tests ─────────────────────────────────────────────────────

class TestMetropolisIsing:

    def _setup_ising(self, L=4):
        from papersim.lattice.square import build_square
        from papersim.algorithms.metropolis import seed_rng
        lat = build_square(L)
        spins = np.ones(lat.num_sites, dtype=np.int8)
        rng = seed_rng(42)
        return lat, spins, rng

    def test_ground_state_stable_at_low_T(self):
        from papersim.algorithms.metropolis import run_ising_sweeps
        lat, spins, rng = self._setup_ising()
        beta = 10.0  # very low T
        spins, rng, _ = run_ising_sweeps(spins, beta, 1.0,
                                          lat.neighbors, lat.num_neighbors, rng, 10)
        # At low T, should remain mostly aligned
        m = abs(np.sum(spins)) / len(spins)
        assert m > 0.9

    def test_high_T_disordered(self):
        """At high T with Wolff, system should be disordered (m ~ 0)."""
        from papersim.algorithms.wolff import run_wolff_steps
        from papersim.algorithms.metropolis import seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(8)
        spins = np.ones(lat.num_sites, dtype=np.int8)
        rng = seed_rng(42)
        stack = np.empty(lat.num_sites, dtype=np.int32)
        in_cluster = np.empty(lat.num_sites, dtype=np.bool_)
        # At high T, Wolff clusters are small → rapid decorrelation
        spins, rng, _ = run_wolff_steps(spins, 0.1, 1.0,
                                         lat.neighbors, lat.num_neighbors,
                                         rng, stack, in_cluster, 500)
        m = abs(np.sum(spins)) / len(spins)
        assert m < 0.6

    def test_energy_ground_state(self):
        from papersim.algorithms.metropolis import ising_energy
        from papersim.lattice.square import build_square
        lat = build_square(4)
        # All spins up: E = -J * num_edges
        spins = np.ones(lat.num_sites, dtype=np.int8)
        E = ising_energy(spins, 1.0, lat.neighbors, lat.num_neighbors)
        assert E == pytest.approx(-lat.num_edges)


class TestMetropolisPotts:

    def test_potts_ground_state(self):
        from papersim.algorithms.metropolis import potts_energy
        from papersim.lattice.square import build_square
        lat = build_square(4)
        # All same state: E = -J * num_edges
        spins = np.zeros(lat.num_sites, dtype=np.int32)
        E = potts_energy(spins, 1.0, lat.neighbors, lat.num_neighbors)
        assert E == pytest.approx(-lat.num_edges)

    def test_potts_sweep_runs(self):
        from papersim.algorithms.metropolis import potts_sweep, seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(4)
        spins = np.zeros(lat.num_sites, dtype=np.int32)
        rng = seed_rng(123)
        spins, rng, acc = potts_sweep(spins, 1.0, 1.0, 3,
                                       lat.neighbors, lat.num_neighbors, rng)
        assert acc >= 0


class TestMetropolisClock:

    def test_clock_ground_state_energy(self):
        from papersim.algorithms.metropolis import clock_energy
        from papersim.lattice.square import build_square
        lat = build_square(4)
        # All same state (s=0): cos(0)=1, so E = -J * num_edges
        spins = np.zeros(lat.num_sites, dtype=np.int32)
        E = clock_energy(spins, 1.0, 6, lat.neighbors, lat.num_neighbors)
        assert E == pytest.approx(-lat.num_edges)

    def test_clock_sweep_runs(self):
        from papersim.algorithms.metropolis import clock_sweep, seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(4)
        spins = np.zeros(lat.num_sites, dtype=np.int32)
        rng = seed_rng(42)
        spins, rng, acc = clock_sweep(spins, 1.0, 1.0, 6,
                                       lat.neighbors, lat.num_neighbors, rng)
        assert acc >= 0

    def test_clock_q2_matches_ising_energy(self):
        """q=2 clock has cos(pi*(s_i-s_j)) = +-1, same as Ising."""
        from papersim.algorithms.metropolis import clock_energy, ising_energy
        from papersim.lattice.square import build_square
        lat = build_square(4)
        # Map Ising +-1 to clock 0/1: s_ising = 1 - 2*s_clock
        ising_spins = np.ones(lat.num_sites, dtype=np.int8)
        clock_spins = np.zeros(lat.num_sites, dtype=np.int32)  # all 0 = all aligned
        E_ising = ising_energy(ising_spins, 1.0, lat.neighbors, lat.num_neighbors)
        E_clock = clock_energy(clock_spins, 1.0, 2, lat.neighbors, lat.num_neighbors)
        assert E_ising == pytest.approx(E_clock)

    def test_clock_magnetization_ordered(self):
        from papersim.algorithms.metropolis import clock_magnetization
        spins = np.zeros(16, dtype=np.int32)  # all angle 0
        m = clock_magnetization(spins, 6)
        assert m == pytest.approx(1.0)

    def test_clock_magnetization_disordered(self):
        from papersim.algorithms.metropolis import clock_magnetization
        # Uniform distribution over 6 states → m ~ 0 for large N
        q = 6
        spins = np.array([k % q for k in range(600)], dtype=np.int32)
        m = clock_magnetization(spins, q)
        assert m < 0.1

    def test_clock_low_T_ordered(self):
        """At very low T, clock model should remain ordered."""
        from papersim.algorithms.metropolis import clock_sweep, clock_magnetization, seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(8)
        spins = np.zeros(lat.num_sites, dtype=np.int32)
        rng = seed_rng(42)
        for _ in range(50):
            rng = np.uint64(rng)
            spins, rng, _ = clock_sweep(spins, 10.0, 1.0, 6,
                                         lat.neighbors, lat.num_neighbors, rng)
        m = clock_magnetization(spins, 6)
        assert m > 0.9


class TestMetropolisXY:

    def test_xy_ground_state_energy(self):
        from papersim.algorithms.metropolis import xy_energy
        from papersim.lattice.square import build_square
        lat = build_square(4)
        # All angles 0: E = -J * num_edges (all cos(0)=1)
        angles = np.zeros(lat.num_sites, dtype=np.float64)
        E = xy_energy(angles, 1.0, lat.neighbors, lat.num_neighbors)
        assert E == pytest.approx(-lat.num_edges)

    def test_xy_sweep_runs(self):
        from papersim.algorithms.metropolis import xy_sweep, seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(4)
        angles = np.zeros(lat.num_sites, dtype=np.float64)
        rng = seed_rng(42)
        angles, rng, acc = xy_sweep(angles, 1.0, 1.0,
                                     lat.neighbors, lat.num_neighbors, rng)
        assert acc >= 0


class TestWolff:

    def test_wolff_flips_cluster(self):
        from papersim.algorithms.wolff import wolff_step
        from papersim.algorithms.metropolis import seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(4)
        spins = np.ones(lat.num_sites, dtype=np.int8)
        stack = np.empty(lat.num_sites, dtype=np.int32)
        in_cluster = np.empty(lat.num_sites, dtype=np.bool_)
        rng = seed_rng(42)
        spins, rng, cs = wolff_step(spins, 10.0, 1.0,  # low T → big cluster
                                     lat.neighbors, lat.num_neighbors,
                                     rng, stack, in_cluster)
        assert cs > 0
        # At low T, cluster should be large (likely all N)
        assert cs >= lat.num_sites // 2

    def test_wolff_high_T_small_clusters(self):
        from papersim.algorithms.wolff import wolff_step
        from papersim.algorithms.metropolis import seed_rng
        from papersim.lattice.square import build_square
        lat = build_square(8)
        spins = np.ones(lat.num_sites, dtype=np.int8)
        stack = np.empty(lat.num_sites, dtype=np.int32)
        in_cluster = np.empty(lat.num_sites, dtype=np.bool_)
        rng = seed_rng(42)
        # High T → p_add ≈ 0 → cluster size ≈ 1
        spins, rng, cs = wolff_step(spins, 0.01, 1.0,
                                     lat.neighbors, lat.num_neighbors,
                                     rng, stack, in_cluster)
        assert cs < lat.num_sites // 2


# ── Observable tests ────────────────────────────────────────────────────

class TestSpinObservables:

    def test_ising_mag_all_up(self):
        from papersim.observables.spin_obs import ising_magnetization_density
        spins = np.ones(16, dtype=np.int8)
        assert ising_magnetization_density(spins) == pytest.approx(1.0)

    def test_ising_mag_half(self):
        from papersim.observables.spin_obs import ising_magnetization_density
        spins = np.array([1, -1] * 8, dtype=np.int8)
        assert ising_magnetization_density(spins) == pytest.approx(0.0)

    def test_binder_ordered(self):
        from papersim.observables.spin_obs import binder_cumulant
        # For perfectly ordered system: m=1 always, U4 = 1 - 1/3 = 2/3
        m2 = np.ones(100)
        m4 = np.ones(100)
        U4 = binder_cumulant(m2, m4)
        assert U4 == pytest.approx(2.0 / 3.0)

    def test_specific_heat_no_fluctuation(self):
        from papersim.observables.spin_obs import specific_heat
        E = np.full(100, -32.0)  # constant energy → Cv = 0
        Cv = specific_heat(E, 1.0, 16)
        assert Cv == pytest.approx(0.0, abs=1e-10)


# ── Analysis tests ──────────────────────────────────────────────────────

class TestErrorAnalysis:

    def test_binning_uncorrelated(self):
        from papersim.analysis.error import binning_analysis
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 1024)
        bin_sizes, errors, tau = binning_analysis(data)
        # For uncorrelated data, tau should be small
        assert tau < 2.0

    def test_jackknife_mean(self):
        from papersim.analysis.error import jackknife
        data = np.arange(10, dtype=float)
        est, err = jackknife(data)
        assert est == pytest.approx(4.5)
        assert err > 0

    def test_bootstrap_mean(self):
        from papersim.analysis.error import bootstrap
        data = np.ones(100, dtype=float)
        est, err = bootstrap(data)
        assert est == pytest.approx(1.0)
        assert err == pytest.approx(0.0, abs=1e-10)

    def test_autocorrelation_white_noise(self):
        from papersim.analysis.error import autocorrelation_time
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 2048)
        tau = autocorrelation_time(data)
        assert tau < 2.0  # should be ~0.5 for white noise


# ── Skill registry tests ───────────────────────────────────────────────

class TestSkillRegistry:

    def test_ising_registered(self):
        from papersim.skills import SKILL_REGISTRY
        assert "ising" in SKILL_REGISTRY

    def test_loop_model_registered(self):
        from papersim.skills import SKILL_REGISTRY
        assert "loop_model" in SKILL_REGISTRY

    def test_find_skill(self):
        from papersim.skills import find_skill
        skill = find_skill("2D Ising model on square lattice")
        assert skill is not None
        assert skill.name == "ising"

    def test_find_xy(self):
        from papersim.skills import find_skill
        skill = find_skill("classical XY model with BKT transition")
        assert skill is not None
        assert skill.name == "xy"

    def test_find_loop(self):
        from papersim.skills import find_skill
        skill = find_skill("O(n) loop model on honeycomb lattice with worm algorithm")
        assert skill is not None
        assert skill.name == "loop_model"

    def test_find_clock(self):
        from papersim.skills import find_skill
        skill = find_skill("6-state clock model on square lattice")
        assert skill is not None
        assert skill.name == "clock"

    def test_clock_not_confused_with_potts(self):
        from papersim.skills import find_skill
        skill = find_skill("clock model Z_q discrete XY")
        assert skill is not None
        assert skill.name == "clock"

    def test_benchmarks_present(self):
        from papersim.skills import SKILL_REGISTRY
        ising = SKILL_REGISTRY["ising"]
        assert "square_Tc" in ising.benchmarks
        assert "2.269" in ising.benchmarks["square_Tc"]
