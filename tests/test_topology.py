"""Tests for topology utilities (BFS, bridge detection, components)."""

import numpy as np
import pytest
from papersim.lattice.honeycomb import build_honeycomb
from papersim.lattice.topology import (
    bfs_connected,
    is_bridge,
    count_components,
    component_sizes,
)


def _make_workspace(lat):
    """Pre-allocate BFS workspace arrays."""
    queue = np.zeros(lat.num_sites, dtype=np.int32)
    visited = np.zeros(lat.num_sites, dtype=np.int8)
    return queue, visited


class TestBFSConnected:
    """BFS reachability on occupied edges."""

    def test_empty_config_disconnected(self):
        """With no edges occupied, distinct sites are unreachable."""
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        q, v = _make_workspace(lat)
        assert not bfs_connected(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, 0, 1, q, v,
        )

    def test_self_always_connected(self):
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        q, v = _make_workspace(lat)
        assert bfs_connected(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, 5, 5, q, v,
        )

    def test_single_edge_connects_endpoints(self):
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        # Occupy edge 0
        edge_config[0] = 1
        a, b = lat.edge_sites[0]
        q, v = _make_workspace(lat)
        assert bfs_connected(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, a, b, q, v,
        )

    def test_full_config_all_connected(self):
        """With all edges occupied, the lattice is connected."""
        lat = build_honeycomb(4)
        edge_config = np.ones(lat.num_edges, dtype=np.int8)
        q, v = _make_workspace(lat)
        # Check a few random pairs
        for a, b in [(0, lat.num_sites - 1), (1, lat.num_sites // 2)]:
            assert bfs_connected(
                edge_config, lat.neighbors, lat.num_neighbors,
                lat.edge_of, a, b, q, v,
            )

    def test_path_connectivity(self):
        """Occupy a chain of edges; endpoints of chain are connected."""
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        # Build a path: start from site 0, follow edges
        path_sites = [0]
        for step in range(4):
            site = path_sites[-1]
            # Pick first unoccupied edge from this site
            for k in range(lat.num_neighbors[site]):
                e = lat.edge_of[site, k]
                nbr = lat.neighbors[site, k]
                if edge_config[e] == 0 and nbr not in path_sites:
                    edge_config[e] = 1
                    path_sites.append(nbr)
                    break
        q, v = _make_workspace(lat)
        assert bfs_connected(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, path_sites[0], path_sites[-1], q, v,
        )


class TestIsBridge:
    """Bridge detection in occupied subgraph."""

    def test_single_edge_is_bridge(self):
        """A lone occupied edge is always a bridge."""
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        edge_config[0] = 1
        q, v = _make_workspace(lat)
        assert is_bridge(
            edge_config, 0, lat.edge_sites,
            lat.neighbors, lat.num_neighbors, lat.edge_of, q, v,
        )

    def test_unoccupied_edge_not_bridge(self):
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        q, v = _make_workspace(lat)
        assert not is_bridge(
            edge_config, 0, lat.edge_sites,
            lat.neighbors, lat.num_neighbors, lat.edge_of, q, v,
        )

    def test_triangle_no_bridge(self):
        """In a cycle (3 edges forming a loop), no edge is a bridge."""
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        q, v = _make_workspace(lat)

        # Find a 4-cycle or 6-cycle (honeycomb has 6-cycles)
        # Brute force: occupy all edges, none is a bridge on a connected graph
        # with multiple paths between any pair.
        edge_config[:] = 1
        # On the full honeycomb (L=4), removing any single edge still leaves
        # the graph connected (it has cycles), so no edge is a bridge.
        for e in range(lat.num_edges):
            assert not is_bridge(
                edge_config, e, lat.edge_sites,
                lat.neighbors, lat.num_neighbors, lat.edge_of, q, v,
            ), f"Edge {e} is incorrectly identified as a bridge on full lattice"


class TestCountComponents:
    """Component counting in occupied subgraph."""

    def test_empty_zero_components(self):
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        degree = np.zeros(lat.num_sites, dtype=np.int32)
        q, v = _make_workspace(lat)
        assert count_components(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, degree, q, v,
        ) == 0

    def test_full_one_component(self):
        lat = build_honeycomb(4)
        edge_config = np.ones(lat.num_edges, dtype=np.int8)
        # Compute degree
        degree = np.zeros(lat.num_sites, dtype=np.int32)
        for e in range(lat.num_edges):
            a, b = lat.edge_sites[e]
            degree[a] += 1
            degree[b] += 1
        q, v = _make_workspace(lat)
        assert count_components(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, degree, q, v,
        ) == 1

    def test_two_isolated_edges(self):
        """Two non-adjacent occupied edges → 2 components."""
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        degree = np.zeros(lat.num_sites, dtype=np.int32)

        # Find two edges that share no endpoint
        e1 = 0
        a1, b1 = lat.edge_sites[e1]
        for e2 in range(1, lat.num_edges):
            a2, b2 = lat.edge_sites[e2]
            if a2 != a1 and a2 != b1 and b2 != a1 and b2 != b1:
                break

        edge_config[e1] = 1
        edge_config[e2] = 1
        degree[a1] += 1
        degree[b1] += 1
        degree[a2] += 1
        degree[b2] += 1

        q, v = _make_workspace(lat)
        assert count_components(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, degree, q, v,
        ) == 2


class TestComponentSizes:
    """Component size measurement."""

    def test_single_edge_one_component(self):
        lat = build_honeycomb(4)
        edge_config = np.zeros(lat.num_edges, dtype=np.int8)
        degree = np.zeros(lat.num_sites, dtype=np.int32)
        edge_config[0] = 1
        a, b = lat.edge_sites[0]
        degree[a] += 1
        degree[b] += 1

        q, v = _make_workspace(lat)
        sizes = np.zeros(lat.num_sites, dtype=np.int32)
        n = component_sizes(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, degree, q, v, sizes,
        )
        assert n == 1
        assert sizes[0] == 1  # 1 edge

    def test_full_lattice_edge_count(self):
        lat = build_honeycomb(4)
        edge_config = np.ones(lat.num_edges, dtype=np.int8)
        degree = np.zeros(lat.num_sites, dtype=np.int32)
        for e in range(lat.num_edges):
            a, b = lat.edge_sites[e]
            degree[a] += 1
            degree[b] += 1

        q, v = _make_workspace(lat)
        sizes = np.zeros(lat.num_sites, dtype=np.int32)
        n = component_sizes(
            edge_config, lat.neighbors, lat.num_neighbors,
            lat.edge_of, degree, q, v, sizes,
        )
        assert n == 1
        assert sizes[0] == lat.num_edges
