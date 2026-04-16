"""Diamond lattice builder with periodic boundary conditions.

Construction:
    Two interpenetrating FCC sublattices offset by (1/4, 1/4, 1/4).
    Conventional cubic cell with 8 atoms (4 on each sublattice).
    Each atom has exactly 4 nearest neighbors (tetrahedral coordination).

    8*L^3 sites, 16*L^3 edges, coordination 4, bipartite.
    Site index = ((cx*L + cy)*L + cz)*8 + basis.
"""

import numpy as np
from .base import LatticeData

# Basis atom positions in fractional coordinates of the cubic cell.
# Sublattice A (FCC): basis 0-3
# Sublattice B (shifted FCC): basis 4-7
_BASIS = np.array([
    [0.00, 0.00, 0.00],   # A0
    [0.50, 0.50, 0.00],   # A1
    [0.50, 0.00, 0.50],   # A2
    [0.00, 0.50, 0.50],   # A3
    [0.25, 0.25, 0.25],   # B0
    [0.75, 0.75, 0.25],   # B1
    [0.75, 0.25, 0.75],   # B2
    [0.25, 0.75, 0.75],   # B3
])

# Bond table: for each A-sublattice atom (basis 0-3), the 4 B-sublattice
# neighbors as (b_basis, (dcx, dcy, dcz)) cell offsets.
# Derived from the tetrahedral displacement vectors d = +/-(1/4,1/4,1/4)
# with sign permutations appropriate to each FCC site.
_A_TO_B_BONDS = [
    # A0 at (0,0,0)
    [(4, (0, 0, 0)), (7, (0, -1, -1)), (6, (-1, 0, -1)), (5, (-1, -1, 0))],
    # A1 at (1/2,1/2,0)
    [(5, (0, 0, 0)), (6, (0, 0, -1)), (7, (0, 0, -1)), (4, (0, 0, 0))],
    # A2 at (1/2,0,1/2)
    [(6, (0, 0, 0)), (5, (0, -1, 0)), (4, (0, 0, 0)), (7, (0, -1, 0))],
    # A3 at (0,1/2,1/2)
    [(7, (0, 0, 0)), (4, (0, 0, 0)), (5, (-1, 0, 0)), (6, (-1, 0, 0))],
]


def build_diamond(L: int) -> LatticeData:
    """Build a diamond lattice of linear size L (L x L x L unit cells).

    Returns a LatticeData with:
        num_sites   = 8 * L^3
        num_edges   = 16 * L^3
        coordination = 4
        bipartite   = True (sublattice 0 = A, 1 = B)
    """
    if L < 2:
        raise ValueError(f"L must be >= 2, got {L}")

    atoms_per_cell = 8
    num_sites = atoms_per_cell * L * L * L
    num_edges = 16 * L * L * L  # 4 bonds per atom / 2
    coordination = 4

    neighbors = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_of = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_sites = np.empty((num_edges, 2), dtype=np.int32)
    edge_weight = np.ones(num_edges, dtype=np.float64)
    sublattice = np.empty(num_sites, dtype=np.int8)
    num_neighbors_arr = np.full(num_sites, coordination, dtype=np.int32)
    positions = np.empty((num_sites, 3), dtype=np.float64)

    def site_idx(cx, cy, cz, b):
        return ((cx * L + cy) * L + cz) * atoms_per_cell + b

    # Positions and sublattice assignment
    for cx in range(L):
        for cy in range(L):
            for cz in range(L):
                for b in range(atoms_per_cell):
                    s = site_idx(cx, cy, cz, b)
                    positions[s] = np.array([cx, cy, cz], dtype=np.float64) + _BASIS[b]
                    sublattice[s] = 0 if b < 4 else 1

    # Build edges: iterate over A-sublattice atoms and create bonds to B neighbors.
    # Each A-atom has 4 bonds; each bond is created once (A -> B).
    edge_idx = 0
    # Track which neighbor slot to use for each site
    slot = np.zeros(num_sites, dtype=np.int32)

    for cx in range(L):
        for cy in range(L):
            for cz in range(L):
                for a_basis in range(4):
                    a_site = site_idx(cx, cy, cz, a_basis)
                    for b_basis, (dcx, dcy, dcz) in _A_TO_B_BONDS[a_basis]:
                        bx = (cx + dcx) % L
                        by = (cy + dcy) % L
                        bz = (cz + dcz) % L
                        b_site = site_idx(bx, by, bz, b_basis)

                        edge_sites[edge_idx] = [a_site, b_site]

                        a_slot = slot[a_site]
                        neighbors[a_site, a_slot] = b_site
                        edge_of[a_site, a_slot] = edge_idx
                        slot[a_site] += 1

                        b_slot = slot[b_site]
                        neighbors[b_site, b_slot] = a_site
                        edge_of[b_site, b_slot] = edge_idx
                        slot[b_site] += 1

                        edge_idx += 1

    assert edge_idx == num_edges, f"Expected {num_edges} edges, got {edge_idx}"

    return LatticeData(
        num_sites=num_sites,
        num_edges=num_edges,
        coordination=coordination,
        neighbors=neighbors,
        edge_of=edge_of,
        edge_sites=edge_sites,
        edge_weight=edge_weight,
        sublattice=sublattice,
        num_neighbors=num_neighbors_arr,
        positions=positions,
    )
