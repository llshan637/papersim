"""Honeycomb lattice builder with periodic boundary conditions.

Brick-wall construction:
    L must be even.  The lattice has 2*L*L sites and 3*L*L edges.

    Unit cell (row r, col c) contains two sites:
        A-sublattice: index = 2*(r*L + c)
        B-sublattice: index = 2*(r*L + c) + 1

    For even rows the brick-wall neighbors of (r, c, sub) are:
        A(r,c) -- B(r,c)           intra-cell horizontal
        A(r,c) -- B(r-1,c)         vertical bond (up)
        A(r,c) -- B(r,c-1)         inter-cell horizontal (left)

    For odd rows the shift flips — see _neighbor_list below.

    Periodic boundary: r mod L, c mod L.
"""

import numpy as np
from .base import LatticeData


def build_honeycomb(L: int) -> LatticeData:
    """Build a honeycomb lattice of linear size L (must be even).

    Returns a LatticeData with:
        num_sites  = 2 * L * L
        num_edges  = 3 * L * L
        coordination = 3
    """
    if L < 2 or L % 2 != 0:
        raise ValueError(f"L must be a positive even integer, got {L}")

    num_cells = L * L
    num_sites = 2 * num_cells
    num_edges = 3 * num_cells
    coordination = 3

    neighbors = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_of = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_sites = np.empty((num_edges, 2), dtype=np.int32)
    edge_weight = np.ones(num_edges, dtype=np.float64)
    sublattice = np.empty(num_sites, dtype=np.int8)
    num_neighbors = np.full(num_sites, coordination, dtype=np.int32)
    positions = np.empty((num_sites, 2), dtype=np.float64)

    # Assign sublattice labels
    for i in range(num_sites):
        sublattice[i] = i % 2  # 0=A, 1=B

    # Real-space positions (for visualization / long-range distance)
    # Honeycomb with lattice constant a=1:
    #   A at (sqrt(3)*c + sqrt(3)/2 * (r%2), r * 3/2)
    #   B at (sqrt(3)*c + sqrt(3)/2 * (r%2) + sqrt(3)/2, r * 3/2 + 1)
    # Simplified brick-wall:
    sqrt3 = np.sqrt(3.0)
    for r in range(L):
        for c in range(L):
            cell = r * L + c
            x_offset = 0.5 * (r % 2)
            # A site
            positions[2 * cell, 0] = sqrt3 * (c + x_offset)
            positions[2 * cell, 1] = 1.5 * r
            # B site
            positions[2 * cell + 1, 0] = sqrt3 * (c + x_offset) + sqrt3 / 2.0
            positions[2 * cell + 1, 1] = 1.5 * r + 1.0

    # Build edges
    # Each unit cell (r, c) contributes 3 edges originating from its A-site.
    # Edge types for A(r,c):
    #   0: A(r,c) -- B(r,c)         intra-cell
    #   1: A(r,c) -- B(r-1, c')     vertical, c' depends on row parity
    #   2: A(r,c) -- B(r, c-1)      if even row; B(r, c) shifted if odd row
    #
    # Brick-wall convention (consistent with Liu-Deng-Garoni):
    #   Even row r:  A(r,c) connects to B(r,c), B(r-1,c), B(r, c-1)
    #   Odd row r:   A(r,c) connects to B(r,c), B(r-1,c+1), B(r, c+1)
    #
    # But since the honeycomb is bipartite and each B has exactly 3 A-neighbors,
    # we only assign edges from A-sites to avoid double-counting.

    edge_idx = 0
    for r in range(L):
        for c in range(L):
            cell = r * L + c
            site_a = 2 * cell  # A-sublattice site

            if r % 2 == 0:
                # Bond 0: A(r,c) -- B(r,c)  (intra-cell)
                b0 = 2 * cell + 1
                # Bond 1: A(r,c) -- B(r-1,c)  (vertical up)
                r1 = (r - 1) % L
                b1 = 2 * (r1 * L + c) + 1
                # Bond 2: A(r,c) -- B(r, c-1)  (left)
                c2 = (c - 1) % L
                b2 = 2 * (r * L + c2) + 1
            else:
                # Bond 0: A(r,c) -- B(r,c)  (intra-cell)
                b0 = 2 * cell + 1
                # Bond 1: A(r,c) -- B(r-1, c+1)  (vertical up-right)
                r1 = (r - 1) % L
                c1 = (c + 1) % L
                b1 = 2 * (r1 * L + c1) + 1
                # Bond 2: A(r,c) -- B(r, c+1)  (right)
                c2 = (c + 1) % L
                b2 = 2 * (r * L + c2) + 1

            for slot, site_b in enumerate([b0, b1, b2]):
                edge_sites[edge_idx] = [site_a, site_b]

                # A-site neighbor list
                neighbors[site_a, slot] = site_b
                edge_of[site_a, slot] = edge_idx

                # B-site neighbor list: find next free slot
                for s in range(coordination):
                    if neighbors[site_b, s] == -1:
                        neighbors[site_b, s] = site_a
                        edge_of[site_b, s] = edge_idx
                        break

                edge_idx += 1

    assert edge_idx == num_edges

    lat = LatticeData(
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
    return lat
