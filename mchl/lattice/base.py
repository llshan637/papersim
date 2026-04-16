"""Lattice data interface for worm Monte Carlo simulations.

All lattice representations reduce to this flat-array structure
so that Numba JIT kernels can consume them without Python overhead.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class LatticeData:
    """Flat-array lattice representation consumable by Numba kernels.

    Supports both fixed-coordination lattices (honeycomb, coord=3) and
    variable-connectivity lattices (long-range, variable num_neighbors).

    Arrays
    ------
    neighbors : (num_sites, max_neighbors) int32, padded with -1
        Neighbor site indices for each site.
    edge_of : (num_sites, max_neighbors) int32, padded with -1
        Edge index corresponding to each neighbor slot.
    edge_sites : (num_edges, 2) int32
        The two endpoint sites for each edge.
    edge_weight : (num_edges,) float64
        Coupling strength per edge (1.0 for short-range uniform).
    sublattice : (num_sites,) int8
        Sublattice label (0 or 1 for bipartite lattices, -1 if N/A).
    num_neighbors : (num_sites,) int32
        Actual neighbor count per site (rest of row is padding).
    positions : (num_sites, D) float64, D=2 or 3
        Real-space coordinates (needed for long-range distance computation).
    """

    num_sites: int
    num_edges: int
    coordination: int  # max degree (3 for honeycomb)

    neighbors: np.ndarray
    edge_of: np.ndarray
    edge_sites: np.ndarray
    edge_weight: np.ndarray
    sublattice: np.ndarray
    num_neighbors: np.ndarray
    positions: np.ndarray

    def validate(self) -> None:
        """Sanity-check shapes and reciprocity."""
        N, E, Z = self.num_sites, self.num_edges, self.coordination
        assert self.neighbors.shape == (N, Z), f"neighbors shape {self.neighbors.shape} != ({N}, {Z})"
        assert self.edge_of.shape == (N, Z), f"edge_of shape {self.edge_of.shape} != ({N}, {Z})"
        assert self.edge_sites.shape == (E, 2), f"edge_sites shape {self.edge_sites.shape} != ({E}, 2)"
        assert self.edge_weight.shape == (E,), f"edge_weight shape {self.edge_weight.shape} != ({E},)"
        assert self.sublattice.shape == (N,), f"sublattice shape {self.sublattice.shape} != ({N},)"
        assert self.num_neighbors.shape == (N,), f"num_neighbors shape {self.num_neighbors.shape} != ({N},)"
        D = self.positions.shape[1] if self.positions.ndim == 2 else 0
        assert self.positions.ndim == 2 and D in (2, 3), (
            f"positions shape {self.positions.shape}, expected ({N}, 2) or ({N}, 3)"
        )
        assert self.positions.shape[0] == N, f"positions rows {self.positions.shape[0]} != {N}"

        # Every site's neighbor count <= coordination
        assert np.all(self.num_neighbors <= Z)
        assert np.all(self.num_neighbors >= 0)

        # Padding is -1
        for i in range(N):
            nn = self.num_neighbors[i]
            assert np.all(self.neighbors[i, nn:] == -1)
            assert np.all(self.edge_of[i, nn:] == -1)

        # Neighbor reciprocity: if j in neighbors[i] via edge e,
        # then i in neighbors[j] via the same edge e.
        for i in range(N):
            for k in range(self.num_neighbors[i]):
                j = self.neighbors[i, k]
                e = self.edge_of[i, k]
                # j must list i as neighbor with same edge
                j_nbrs = self.neighbors[j, : self.num_neighbors[j]]
                j_edges = self.edge_of[j, : self.num_neighbors[j]]
                mask = (j_nbrs == i) & (j_edges == e)
                assert np.any(mask), f"Reciprocity failed: site {i}->site {j} edge {e}"

        # edge_sites consistency
        for e_idx in range(E):
            a, b = self.edge_sites[e_idx]
            assert 0 <= a < N and 0 <= b < N

        # edge_weight positive
        assert np.all(self.edge_weight > 0)
