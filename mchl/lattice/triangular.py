"""Triangular lattice builder with periodic boundary conditions.

Construction:
    L*L sites, 3*L*L edges, coordination 6.
    Site index = r * L + c.
    Neighbor directions (6): right, upper-right, up, left, lower-left, down.
    PBC: L must be even for consistent wrapping.
"""

import numpy as np
from .base import LatticeData


def build_triangular(L: int) -> LatticeData:
    """Build a triangular lattice of linear size L (must be even).

    Returns a LatticeData with:
        num_sites  = L * L
        num_edges  = 3 * L * L
        coordination = 6
    """
    if L < 2 or L % 2 != 0:
        raise ValueError(f"L must be a positive even integer, got {L}")

    num_sites = L * L
    num_edges = 3 * num_sites
    coordination = 6

    neighbors = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_of = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_sites = np.empty((num_edges, 2), dtype=np.int32)
    edge_weight = np.ones(num_edges, dtype=np.float64)
    sublattice = np.zeros(num_sites, dtype=np.int8)  # triangular is not bipartite
    num_neighbors = np.full(num_sites, coordination, dtype=np.int32)
    positions = np.empty((num_sites, 2), dtype=np.float64)

    # Positions: row-offset coordinates
    for r in range(L):
        for c in range(L):
            site = r * L + c
            positions[site, 0] = c + 0.5 * r
            positions[site, 1] = r * np.sqrt(3.0) / 2.0

    # Edges: each site contributes 3 edges (right, upper-right, up).
    # Neighbor order: 0=right, 1=upper-right, 2=upper-left, 3=left, 4=lower-left, 5=lower-right
    # We generate bonds for directions 0, 1, 2 only (positive directions).
    edge_idx = 0
    for r in range(L):
        for c in range(L):
            site = r * L + c

            # Direction 0: right
            c_r = (c + 1) % L
            right = r * L + c_r
            edge_sites[edge_idx] = [site, right]
            neighbors[site, 0] = right
            edge_of[site, 0] = edge_idx
            neighbors[right, 3] = site  # slot 3 = left
            edge_of[right, 3] = edge_idx
            edge_idx += 1

            # Direction 1: upper-right (r+1, c on even rows; r+1, c+1 on odd rows)
            r_u = (r + 1) % L
            c_ur = c  # offset-coordinate upper-right
            ur = r_u * L + c_ur
            edge_sites[edge_idx] = [site, ur]
            neighbors[site, 1] = ur
            edge_of[site, 1] = edge_idx
            neighbors[ur, 4] = site  # slot 4 = lower-left
            edge_of[ur, 4] = edge_idx
            edge_idx += 1

            # Direction 2: upper-left (r+1, c-1)
            c_ul = (c - 1) % L
            ul = r_u * L + c_ul
            edge_sites[edge_idx] = [site, ul]
            neighbors[site, 2] = ul
            edge_of[site, 2] = edge_idx
            neighbors[ul, 5] = site  # slot 5 = lower-right
            edge_of[ul, 5] = edge_idx
            edge_idx += 1

    assert edge_idx == num_edges

    return LatticeData(
        num_sites=num_sites,
        num_edges=num_edges,
        coordination=coordination,
        neighbors=neighbors,
        edge_of=edge_of,
        edge_sites=edge_sites,
        edge_weight=edge_weight,
        sublattice=sublattice,
        num_neighbors=num_neighbors,
        positions=positions,
    )
