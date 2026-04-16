"""Tests for the diamond lattice builder."""

import numpy as np
import pytest
from papersim.lattice.diamond import build_diamond


class TestBuildDiamond:
    """Structural invariants of the diamond lattice."""

    @pytest.mark.parametrize("L", [2, 3, 4])
    def test_site_and_edge_count(self, L):
        lat = build_diamond(L)
        assert lat.num_sites == 8 * L ** 3
        assert lat.num_edges == 16 * L ** 3

    @pytest.mark.parametrize("L", [2, 3])
    def test_all_degree_four(self, L):
        """Every site on the diamond lattice has exactly 4 neighbors."""
        lat = build_diamond(L)
        assert np.all(lat.num_neighbors == 4)
        assert np.all(lat.neighbors >= 0)

    @pytest.mark.parametrize("L", [2, 3])
    def test_bipartite(self, L):
        """Every edge connects sublattice 0 (A) to sublattice 1 (B)."""
        lat = build_diamond(L)
        for e in range(lat.num_edges):
            a, b = lat.edge_sites[e]
            assert lat.sublattice[a] != lat.sublattice[b], (
                f"Edge {e}: sites {a},{b} on same sublattice"
            )

    @pytest.mark.parametrize("L", [2, 3])
    def test_neighbor_reciprocity(self, L):
        """If j is a neighbor of i via edge e, then i is a neighbor of j via e."""
        lat = build_diamond(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                j = lat.neighbors[i, k]
                e = lat.edge_of[i, k]
                j_nbrs = lat.neighbors[j, : lat.num_neighbors[j]]
                j_edges = lat.edge_of[j, : lat.num_neighbors[j]]
                found = False
                for m in range(lat.num_neighbors[j]):
                    if j_nbrs[m] == i and j_edges[m] == e:
                        found = True
                        break
                assert found, f"Reciprocity fail: {i}->{j} edge {e}"

    @pytest.mark.parametrize("L", [2, 3])
    def test_edge_sites_match_neighbors(self, L):
        """edge_sites[e] should match the pair found via neighbors/edge_of."""
        lat = build_diamond(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                j = lat.neighbors[i, k]
                e = lat.edge_of[i, k]
                a, b = lat.edge_sites[e]
                assert (a == i and b == j) or (a == j and b == i), (
                    f"edge_sites[{e}]={a},{b} doesn't match {i}-{j}"
                )

    @pytest.mark.parametrize("L", [2, 3])
    def test_no_self_loops(self, L):
        lat = build_diamond(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                assert lat.neighbors[i, k] != i

    @pytest.mark.parametrize("L", [2, 3])
    def test_no_duplicate_neighbors(self, L):
        lat = build_diamond(L)
        for i in range(lat.num_sites):
            nbrs = lat.neighbors[i, : lat.num_neighbors[i]]
            assert len(set(nbrs)) == len(nbrs), f"Site {i} has duplicate neighbors"

    @pytest.mark.parametrize("L", [2, 3])
    def test_each_edge_appears_exactly_twice(self, L):
        lat = build_diamond(L)
        edge_count = np.zeros(lat.num_edges, dtype=int)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                e = lat.edge_of[i, k]
                edge_count[e] += 1
        assert np.all(edge_count == 2)

    @pytest.mark.parametrize("L", [2, 3])
    def test_positions_3d(self, L):
        lat = build_diamond(L)
        assert lat.positions.shape == (lat.num_sites, 3)
        assert np.all(np.isfinite(lat.positions))

    @pytest.mark.parametrize("L", [2, 3])
    def test_validate_passes(self, L):
        lat = build_diamond(L)
        lat.validate()

    def test_L_one_rejected(self):
        with pytest.raises(ValueError):
            build_diamond(1)

    @pytest.mark.parametrize("L", [2, 3])
    def test_sublattice_counts(self, L):
        """Half of sites are A (0), half are B (1)."""
        lat = build_diamond(L)
        assert np.sum(lat.sublattice == 0) == lat.num_sites // 2
        assert np.sum(lat.sublattice == 1) == lat.num_sites // 2

    @pytest.mark.parametrize("L", [2, 3])
    def test_bond_lengths_uniform(self, L):
        """All nearest-neighbor bonds should have the same length (sqrt(3)/4)."""
        lat = build_diamond(L)
        lengths = []
        for e in range(lat.num_edges):
            a, b = lat.edge_sites[e]
            diff = lat.positions[b] - lat.positions[a]
            # Handle PBC: minimum image convention
            for d in range(3):
                if diff[d] > L / 2:
                    diff[d] -= L
                elif diff[d] < -L / 2:
                    diff[d] += L
            lengths.append(np.linalg.norm(diff))
        lengths = np.array(lengths)
        expected = np.sqrt(3.0) / 4.0
        assert np.allclose(lengths, expected, atol=1e-10), (
            f"Bond lengths: min={lengths.min():.6f}, max={lengths.max():.6f}, expected={expected:.6f}"
        )
