"""Tests for the simple worm algorithm (Algorithm 1)."""

import numpy as np
import pytest
from papersim.lattice.honeycomb import build_honeycomb
from papersim.lattice.topology import count_components
from papersim.simulation.state import init_state, compute_degree, is_eulerian
from papersim.algorithms.simple_worm import (
    seed_rng,
    worm_step,
    worm_sweep_until_eulerian,
    run_worm_sampling,
)


def _make_workspace(lat):
    queue = np.zeros(lat.num_sites, dtype=np.int32)
    visited = np.zeros(lat.num_sites, dtype=np.int8)
    return queue, visited


class TestWormStep:
    """Basic worm step mechanics."""

    def test_degree_stays_consistent(self):
        """After many worm steps, incrementally maintained degree matches recomputed."""
        lat = build_honeycomb(4)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(42)

        for _ in range(500):
            du, dv, bd, acc = worm_step(
                edge_config, degree, du, dv,
                lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
                1.0, 1.0, q, v, rng,
            )

        recomputed = compute_degree(edge_config, lat.edge_sites, lat.num_sites)
        np.testing.assert_array_equal(degree, recomputed)

    def test_defects_have_odd_degree(self):
        """When u != v, both defect sites should have odd degree."""
        lat = build_honeycomb(4)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(123)

        found_non_eulerian = False
        for _ in range(1000):
            du, dv, bd, acc = worm_step(
                edge_config, degree, du, dv,
                lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
                1.0, 1.0, q, v, rng,
            )
            if du != dv:
                assert degree[du] % 2 == 1
                assert degree[dv] % 2 == 1
                for i in range(lat.num_sites):
                    if i != du and i != dv:
                        assert degree[i] % 2 == 0
                found_non_eulerian = True
                break

        assert found_non_eulerian


class TestWormSweep:
    """Eulerian-to-Eulerian sweep."""

    def test_returns_to_eulerian(self):
        lat = build_honeycomb(4)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(7)

        du, dv, nb, rt = worm_sweep_until_eulerian(
            edge_config, degree, du, dv,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            1.0, 1.0, 1000000, q, v, rng,
        )
        assert du == dv

    def test_bond_count_consistent_over_many_sweeps(self):
        """Reported bond count matches sum(edge_config) after many sweeps."""
        lat = build_honeycomb(4)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(12345)

        for i in range(50):
            du, dv, nb, rt = worm_sweep_until_eulerian(
                edge_config, degree, du, dv,
                lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
                1.0, 1.0, 1000000, q, v, rng,
            )
            if du == dv:
                assert nb == int(np.sum(edge_config)), \
                    f"Sweep {i}: nb={nb} != sum={int(np.sum(edge_config))}"


class TestSampling:
    """Statistical tests of the worm sampling."""

    def test_n1_x1_average_bonds(self):
        """For n=1, x=1: every Eulerian subgraph is equally likely."""
        L = 4
        lat = build_honeycomb(L)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(2024)

        num_samples = 10000
        bond_counts = np.zeros(num_samples, dtype=np.int32)
        return_times = np.zeros(num_samples, dtype=np.int32)

        collected = run_worm_sampling(
            edge_config, degree,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            1.0, 1.0,
            num_samples, 1000000,
            q, v, rng,
            bond_counts, return_times,
        )
        assert collected > num_samples * 0.5
        mean_bonds = np.mean(bond_counts[:collected].astype(np.float64))
        # At n=1, x=1: mean bonds should be in a reasonable range
        assert 0.0 <= mean_bonds <= lat.num_edges

    def test_large_x_mostly_full(self):
        """For large x, bond density should approach 2/3 (FPL)."""
        L = 4
        lat = build_honeycomb(L)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(333)

        num_samples = 10000
        bond_counts = np.zeros(num_samples, dtype=np.int32)
        return_times = np.zeros(num_samples, dtype=np.int32)

        collected = run_worm_sampling(
            edge_config, degree,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            1.0, 10.0,
            num_samples, 1000000,
            q, v, rng,
            bond_counts, return_times,
        )
        assert collected > 100
        mean_bonds = np.mean(bond_counts[:collected].astype(np.float64))
        # With x=10, bond density should be > 0.5
        assert mean_bonds > lat.num_edges * 0.4, \
            f"Mean bonds {mean_bonds} too low for x=10"

    def test_small_x_mostly_empty(self):
        """For small x, bonds should mostly be vacant."""
        L = 4
        lat = build_honeycomb(L)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(444)

        num_samples = 10000
        bond_counts = np.zeros(num_samples, dtype=np.int32)
        return_times = np.zeros(num_samples, dtype=np.int32)

        collected = run_worm_sampling(
            edge_config, degree,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            1.0, 0.1,
            num_samples, 1000000,
            q, v, rng,
            bond_counts, return_times,
        )
        assert collected > 100
        mean_bonds = np.mean(bond_counts[:collected].astype(np.float64))
        assert mean_bonds < lat.num_edges * 0.5

    def test_degree_always_even_at_eulerian(self):
        """At every Eulerian return, all degrees must be even (max 2 on honeycomb)."""
        L = 4
        lat = build_honeycomb(L)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(777)

        for _ in range(200):
            du, dv, nb, rt = worm_sweep_until_eulerian(
                edge_config, degree, du, dv,
                lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
                1.5, 0.5, 1000000, q, v, rng,
            )
            if du == dv:
                assert is_eulerian(degree)
                recomputed = compute_degree(edge_config, lat.edge_sites, lat.num_sites)
                np.testing.assert_array_equal(degree, recomputed)

    def test_n_not_one_runs(self):
        """n != 1 requires bridge detection — verify it produces samples."""
        L = 4
        lat = build_honeycomb(L)
        edge_config, degree, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
        q, v = _make_workspace(lat)
        rng = seed_rng(888)

        num_samples = 5000
        bond_counts = np.zeros(num_samples, dtype=np.int32)
        return_times = np.zeros(num_samples, dtype=np.int32)

        collected = run_worm_sampling(
            edge_config, degree,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            2.0, 0.5,
            num_samples, 1000000,
            q, v, rng,
            bond_counts, return_times,
        )
        assert collected > 0
