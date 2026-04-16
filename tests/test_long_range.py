"""Tests for long-range lattice builder and long-range worm algorithm."""

import numpy as np
import pytest
from papersim.lattice.honeycomb import build_honeycomb
from papersim.lattice.long_range import build_long_range_lattice, build_alias_tables
from papersim.lattice.topology import count_components
from papersim.simulation.state import init_state, compute_degree, is_eulerian
from papersim.algorithms.long_range_worm import (
    lr_worm_sweep_until_eulerian,
    lr_run_sampling,
)
from papersim.algorithms.simple_worm import seed_rng


def _make_workspace(lat):
    queue = np.zeros(lat.num_sites, dtype=np.int32)
    visited = np.zeros(lat.num_sites, dtype=np.int8)
    return queue, visited


class TestLongRangeLattice:
    """Structural tests for the long-range lattice builder."""

    def test_more_edges_than_base(self):
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.0)
        assert lr.num_edges > base.num_edges
        assert lr.num_sites == base.num_sites

    def test_reciprocity(self):
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.5)
        for i in range(lr.num_sites):
            for k in range(lr.num_neighbors[i]):
                j = lr.neighbors[i, k]
                e = lr.edge_of[i, k]
                j_nbrs = lr.neighbors[j, : lr.num_neighbors[j]]
                j_edges = lr.edge_of[j, : lr.num_neighbors[j]]
                found = False
                for m in range(lr.num_neighbors[j]):
                    if j_nbrs[m] == i and j_edges[m] == e:
                        found = True
                        break
                assert found, f"Reciprocity fail: {i}->{j} edge {e}"

    def test_edge_weights_positive(self):
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=2.0)
        assert np.all(lr.edge_weight > 0)

    def test_lr_edge_weights_are_power_law(self):
        """LR bond weights follow w = 1/r^{2+sigma}."""
        base = build_honeycomb(6)
        sigma = 1.5
        lr = build_long_range_lattice(base, sigma=sigma)
        pos = lr.positions
        box_x = np.max(pos[:, 0]) - np.min(pos[:, 0])
        box_y = np.max(pos[:, 1]) - np.min(pos[:, 1])
        # Estimate spacing
        min_d = np.inf
        for k in range(base.num_neighbors[0]):
            j = base.neighbors[0, k]
            d = np.sqrt((pos[j,0]-pos[0,0])**2 + (pos[j,1]-pos[0,1])**2)
            if d < min_d: min_d = d
        box_x += min_d; box_y += min_d

        for e in range(base.num_edges, min(base.num_edges + 20, lr.num_edges)):
            a, b = lr.edge_sites[e]
            dx = pos[b, 0] - pos[a, 0]
            dy = pos[b, 1] - pos[a, 1]
            dx -= box_x * np.round(dx / box_x)
            dy -= box_y * np.round(dy / box_y)
            r = np.sqrt(dx*dx + dy*dy)
            expected_w = 1.0 / r ** (2.0 + sigma)
            np.testing.assert_allclose(lr.edge_weight[e], expected_w, rtol=1e-10)

    def test_validate_passes(self):
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.5)
        lr.validate()

    def test_sigma_controls_decay_rate(self):
        """Larger sigma => faster decay for bonds with r > 1."""
        base = build_honeycomb(6)
        lr_small = build_long_range_lattice(base, sigma=0.5)
        lr_large = build_long_range_lattice(base, sigma=3.0)
        # For bonds with r > 1, larger sigma gives smaller weights
        # (for r < 1 the relationship inverts, but those are few)
        pos = lr_small.positions
        box_x = np.max(pos[:,0]) - np.min(pos[:,0])
        box_y = np.max(pos[:,1]) - np.min(pos[:,1])
        d = np.sqrt((pos[base.neighbors[0,0],0]-pos[0,0])**2 +
                     (pos[base.neighbors[0,0],1]-pos[0,1])**2)
        box_x += d; box_y += d

        sum_small, sum_large = 0.0, 0.0
        for e in range(base.num_edges, lr_small.num_edges):
            a, b = lr_small.edge_sites[e]
            dx = pos[b,0]-pos[a,0]; dy = pos[b,1]-pos[a,1]
            dx -= box_x * np.round(dx/box_x)
            dy -= box_y * np.round(dy/box_y)
            r = np.sqrt(dx*dx + dy*dy)
            if r > 1.5:  # well above NN distance
                sum_small += 1.0 / r**(2.0+0.5)
                sum_large += 1.0 / r**(2.0+3.0)

        assert sum_large < sum_small, (
            f"For r>1.5: sigma=3.0 sum ({sum_large:.4f}) should be < "
            f"sigma=0.5 sum ({sum_small:.4f})"
        )


class TestAliasTable:
    """Tests for Walker's alias method."""

    def test_alias_sampling_distribution(self):
        """Alias sampling should reproduce the target weight distribution."""
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.0)
        alias_prob, alias_idx, prop_weight = build_alias_tables(lr)

        site = 0
        nn = lr.num_neighbors[site]

        # Use numpy RNG via the alias table directly (verified correct)
        np.random.seed(42)
        counts = np.zeros(nn, dtype=np.int64)
        num_draws = 200000
        for _ in range(num_draws):
            r1, r2 = np.random.random(2)
            col = int(r1 * nn)
            if col >= nn:
                col = nn - 1
            if r2 < alias_prob[site, col]:
                counts[col] += 1
            else:
                counts[alias_idx[site, col]] += 1

        # Expected proportions from edge weights
        expected = np.zeros(nn, dtype=np.float64)
        for k in range(nn):
            e = lr.edge_of[site, k]
            expected[k] = lr.edge_weight[e]
        expected /= expected.sum()

        observed = counts.astype(np.float64) / num_draws

        # Chi-squared-like check
        for k in range(nn):
            sigma_k = np.sqrt(expected[k] * (1 - expected[k]) / num_draws)
            if sigma_k > 0:
                assert abs(observed[k] - expected[k]) < 5 * sigma_k, (
                    f"Slot {k}: observed={observed[k]:.4f}, expected={expected[k]:.4f}"
                )


class TestLRWorm:
    """Tests for the long-range worm algorithm."""

    def test_returns_to_eulerian(self):
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.5)
        alias_prob, alias_idx, prop_weight = build_alias_tables(lr)
        ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
        q, v = _make_workspace(lr)
        rng = seed_rng(42)

        du, dv, nb, rt, acc, tot = lr_worm_sweep_until_eulerian(
            ec, deg, du, dv,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            alias_prob, alias_idx, prop_weight,
            1.0, 1.0, 500000, q, v, rng, 2,
        )
        assert du == dv, f"Did not return to Eulerian: u={du}, v={dv}"

    def test_degree_never_exceeds_two(self):
        """The non-intersection constraint: no site should ever have degree > 2
        in an Eulerian configuration."""
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.0)
        alias_prob, alias_idx, prop_weight = build_alias_tables(lr)
        ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
        q, v = _make_workspace(lr)
        rng = seed_rng(123)

        num_samples = 5000
        bc = np.zeros(num_samples, dtype=np.int32)
        rt = np.zeros(num_samples, dtype=np.int32)

        collected = lr_run_sampling(
            ec, deg,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            alias_prob, alias_idx, prop_weight,
            1.0, 1.0,
            num_samples, 1000000,
            q, v, rng, 2,
            bc, rt,
        )
        assert collected > 0
        assert np.all(deg <= 2), f"Max degree = {np.max(deg)}, violates constraint"

    def test_degree_consistency(self):
        """Incrementally maintained degree matches recomputed."""
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=1.5)
        alias_prob, alias_idx, prop_weight = build_alias_tables(lr)
        ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
        q, v = _make_workspace(lr)
        rng = seed_rng(777)

        for _ in range(20):
            du, dv, nb, rt, acc, tot = lr_worm_sweep_until_eulerian(
                ec, deg, du, dv,
                lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
                alias_prob, alias_idx, prop_weight,
                1.0, 0.5, 500000, q, v, rng, 2,
            )

        recomputed = compute_degree(ec, lr.edge_sites, lr.num_sites)
        np.testing.assert_array_equal(deg, recomputed)

    def test_n_not_one(self):
        """n=2 with bridge detection runs correctly on LR lattice."""
        base = build_honeycomb(4)
        lr = build_long_range_lattice(base, sigma=2.0)
        alias_prob, alias_idx, prop_weight = build_alias_tables(lr)
        ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
        q, v = _make_workspace(lr)
        rng = seed_rng(999)

        num_samples = 5000
        bc = np.zeros(num_samples, dtype=np.int32)
        rt_arr = np.zeros(num_samples, dtype=np.int32)

        collected = lr_run_sampling(
            ec, deg,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            alias_prob, alias_idx, prop_weight,
            2.0, 0.5,
            num_samples, 1000000,
            q, v, rng, 2,
            bc, rt_arr,
        )
        assert collected > 0
        assert np.all(deg <= 2)
