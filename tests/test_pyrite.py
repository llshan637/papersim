"""Tests for the pyrite lattice builder."""

import numpy as np
import pytest
from papersim.lattice.pyrite import build_pyrite


class TestBuildPyrite:
    """Structural invariants of the pyrite lattice."""

    @pytest.mark.parametrize("L", [2, 3])
    def test_site_and_edge_count(self, L):
        lat = build_pyrite(L)
        assert lat.num_sites == 12 * L ** 3
        assert lat.num_edges == 28 * L ** 3

    @pytest.mark.parametrize("L", [2, 3])
    def test_fe_degree_six(self, L):
        """Fe sites (sublattice 0) have exactly 6 neighbors."""
        lat = build_pyrite(L)
        fe_mask = lat.sublattice == 0
        assert np.all(lat.num_neighbors[fe_mask] == 6)

    @pytest.mark.parametrize("L", [2, 3])
    def test_s_degree_four(self, L):
        """S sites (sublattice 1) have exactly 4 neighbors."""
        lat = build_pyrite(L)
        s_mask = lat.sublattice == 1
        assert np.all(lat.num_neighbors[s_mask] == 4)

    @pytest.mark.parametrize("L", [2, 3])
    def test_sublattice_counts(self, L):
        """4 Fe + 8 S per cell."""
        lat = build_pyrite(L)
        n_fe = np.sum(lat.sublattice == 0)
        n_s = np.sum(lat.sublattice == 1)
        assert n_fe == 4 * L ** 3
        assert n_s == 8 * L ** 3

    @pytest.mark.parametrize("L", [2, 3])
    def test_neighbor_reciprocity(self, L):
        lat = build_pyrite(L)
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
    def test_no_self_loops(self, L):
        lat = build_pyrite(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                assert lat.neighbors[i, k] != i

    @pytest.mark.parametrize("L", [2, 3])
    def test_no_duplicate_neighbors(self, L):
        lat = build_pyrite(L)
        for i in range(lat.num_sites):
            nbrs = lat.neighbors[i, : lat.num_neighbors[i]]
            assert len(set(nbrs)) == len(nbrs), f"Site {i} has duplicate neighbors"

    @pytest.mark.parametrize("L", [2, 3])
    def test_each_edge_appears_exactly_twice(self, L):
        lat = build_pyrite(L)
        edge_count = np.zeros(lat.num_edges, dtype=int)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                e = lat.edge_of[i, k]
                edge_count[e] += 1
        assert np.all(edge_count == 2)

    @pytest.mark.parametrize("L", [2, 3])
    def test_edge_sites_match_neighbors(self, L):
        lat = build_pyrite(L)
        for i in range(lat.num_sites):
            for k in range(lat.num_neighbors[i]):
                j = lat.neighbors[i, k]
                e = lat.edge_of[i, k]
                a, b = lat.edge_sites[e]
                assert (a == i and b == j) or (a == j and b == i)

    @pytest.mark.parametrize("L", [2, 3])
    def test_positions_3d(self, L):
        lat = build_pyrite(L)
        assert lat.positions.shape == (lat.num_sites, 3)
        assert np.all(np.isfinite(lat.positions))

    @pytest.mark.parametrize("L", [2, 3])
    def test_validate_passes(self, L):
        lat = build_pyrite(L)
        lat.validate()

    def test_L_one_rejected(self):
        with pytest.raises(ValueError):
            build_pyrite(1)

    @pytest.mark.parametrize("L", [2, 3])
    def test_fe_s_bond_type(self, L):
        """Fe-S bonds connect sublattice 0 to sublattice 1."""
        lat = build_pyrite(L)
        # Count Fe-S bonds (should be 24 per cell)
        fe_s_count = 0
        s_s_count = 0
        for e in range(lat.num_edges):
            a, b = lat.edge_sites[e]
            sa, sb = lat.sublattice[a], lat.sublattice[b]
            if sa != sb:
                fe_s_count += 1
            else:
                s_s_count += 1
        assert fe_s_count == 24 * L ** 3, f"Fe-S bonds: {fe_s_count}, expected {24 * L**3}"
        assert s_s_count == 4 * L ** 3, f"S-S bonds: {s_s_count}, expected {4 * L**3}"

    @pytest.mark.parametrize("L", [2, 3])
    def test_padding_correct(self, L):
        """S sites (coord 4) should have 2 padded slots (max coord 6)."""
        lat = build_pyrite(L)
        for i in range(lat.num_sites):
            nn = lat.num_neighbors[i]
            # Active slots should be valid
            assert np.all(lat.neighbors[i, :nn] >= 0)
            assert np.all(lat.edge_of[i, :nn] >= 0)
            # Padded slots should be -1
            if nn < lat.coordination:
                assert np.all(lat.neighbors[i, nn:] == -1)
                assert np.all(lat.edge_of[i, nn:] == -1)
