"""Tests for the honeycomb lattice builder."""

import numpy as np
import pytest
from papersim.lattice.honeycomb import build_honeycomb


class TestBuildHoneycomb:
    """Structural invariants of the honeycomb lattice."""

    @pytest.mark.parametrize("L", [2, 4, 6, 8])
    def test_site_and_edge_count(self, L):
        lat = build_honeycomb(L)
        assert lat.num_sites == 2 * L * L
        assert lat.num_edges == 3 * L * L

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_all_degree_three(self, L):
        """Every site on the honeycomb has exactly 3 neighbors."""
        lat = build_honeycomb(L)
        assert np.all(lat.num_neighbors == 3)
        # No padding slots used
        assert np.all(lat.neighbors >= 0)

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_bipartite(self, L):
        """Every edge connects sublattice 0 to sublattice 1."""
        lat = build_honeycomb(L)
        for e in range(lat.num_edges):
            a, b = lat.edge_sites[e]
            assert lat.sublattice[a] != lat.sublattice[b], (
                f"Edge {e}: sites {a},{b} on same sublattice"
            )

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_neighbor_reciprocity(self, L):
        """If j is a neighbor of i via edge e, then i is a neighbor of j via e."""
        lat = build_honeycomb(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                j = lat.neighbors[i, k]
                e = lat.edge_of[i, k]
                # j must have i as neighbor with same edge
                j_nbrs = lat.neighbors[j, : lat.num_neighbors[j]]
                j_edges = lat.edge_of[j, : lat.num_neighbors[j]]
                found = False
                for m in range(lat.num_neighbors[j]):
                    if j_nbrs[m] == i and j_edges[m] == e:
                        found = True
                        break
                assert found, f"Reciprocity fail: {i}->{j} edge {e}"

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_edge_sites_match_neighbors(self, L):
        """edge_sites[e] should match the pair found via neighbors/edge_of."""
        lat = build_honeycomb(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                j = lat.neighbors[i, k]
                e = lat.edge_of[i, k]
                a, b = lat.edge_sites[e]
                assert (a == i and b == j) or (a == j and b == i), (
                    f"edge_sites[{e}]={a},{b} doesn't match {i}-{j}"
                )

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_no_self_loops(self, L):
        """No site is its own neighbor."""
        lat = build_honeycomb(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                assert lat.neighbors[i, k] != i

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_no_duplicate_neighbors(self, L):
        """Each site's neighbor list has no duplicates."""
        lat = build_honeycomb(L)
        for i in range(lat.num_sites):
            nbrs = lat.neighbors[i, : lat.num_neighbors[i]]
            assert len(set(nbrs)) == len(nbrs), f"Site {i} has duplicate neighbors"

    @pytest.mark.parametrize("L", [2, 4, 6])
    def test_validate_passes(self, L):
        """The full validate() check should pass."""
        lat = build_honeycomb(L)
        lat.validate()

    def test_odd_L_rejected(self):
        with pytest.raises(ValueError):
            build_honeycomb(3)

    def test_L_one_rejected(self):
        with pytest.raises(ValueError):
            build_honeycomb(1)

    @pytest.mark.parametrize("L", [4, 6])
    def test_each_edge_appears_exactly_twice_in_neighbor_lists(self, L):
        """Each edge index appears in exactly 2 sites' edge_of arrays."""
        lat = build_honeycomb(L)
        edge_count = np.zeros(lat.num_edges, dtype=int)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                e = lat.edge_of[i, k]
                edge_count[e] += 1
        assert np.all(edge_count == 2), f"Edge counts: {np.unique(edge_count)}"

    @pytest.mark.parametrize("L", [2, 4])
    def test_positions_shape(self, L):
        lat = build_honeycomb(L)
        assert lat.positions.shape == (lat.num_sites, 2)
        # All positions should be finite
        assert np.all(np.isfinite(lat.positions))
