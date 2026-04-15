"""Square lattice builder with periodic boundary conditions.

Construction:
    L*L sites, 2*L*L edges (horizontal + vertical), coordination 4.
    Site index = r * L + c.
    Sublattice: checkerboard (r+c) % 2.
"""

import numpy as np
from .base import LatticeData


def build_square(L: int) -> LatticeData:
    """Build a square lattice of linear size L.

    Returns a LatticeData with:
        num_sites  = L * L
        num_edges  = 2 * L * L
        coordination = 4
    """
    if L < 2:
        raise ValueError(f"L must be >= 2, got {L}")

    num_sites = L * L
    num_edges = 2 * num_sites  # horizontal + vertical
    coordination = 4

    neighbors = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_of = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_sites = np.empty((num_edges, 2), dtype=np.int32)
    edge_weight = np.ones(num_edges, dtype=np.float64)
    sublattice = np.empty(num_sites, dtype=np.int8)
    num_neighbors = np.full(num_sites, coordination, dtype=np.int32)
    positions = np.empty((num_sites, 2), dtype=np.float64)

    # Positions and sublattice
    for r in range(L):
        for c in range(L):
            site = r * L + c
            positions[site, 0] = float(c)
            positions[site, 1] = float(r)
            sublattice[site] = (r + c) % 2

    # Edges: each site contributes a rightward and upward bond.
    # Neighbor order per site: right, up, left, down (slots 0,1,2,3).
    edge_idx = 0
    for r in range(L):
        for c in range(L):
            site = r * L + c

            # Rightward bond: site -- right_neighbor
            c_r = (c + 1) % L
            right = r * L + c_r
            edge_sites[edge_idx] = [site, right]
            neighbors[site, 0] = right
            edge_of[site, 0] = edge_idx
            neighbors[right, 2] = site  # slot 2 = left
            edge_of[right, 2] = edge_idx
            edge_idx += 1

            # Upward bond: site -- up_neighbor
            r_u = (r + 1) % L
            up = r_u * L + c
            edge_sites[edge_idx] = [site, up]
            neighbors[site, 1] = up
            edge_of[site, 1] = edge_idx
            neighbors[up, 3] = site  # slot 3 = down
            edge_of[up, 3] = edge_idx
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
