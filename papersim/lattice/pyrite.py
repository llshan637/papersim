"""Pyrite lattice builder with periodic boundary conditions.

Construction:
    Space group Pa3-bar (No. 205), conventional cubic cell.
    4 Fe atoms at Wyckoff 4a (FCC positions), 8 S atoms at Wyckoff 8c.

    Each Fe has 6 nearest S neighbors (octahedral coordination).
    Each S has 3 nearest Fe neighbors + 1 S dimer partner (tetrahedral).
    Max coordination = 6 (Fe sites).

    12*L^3 sites, 28*L^3 edges (24 Fe-S + 4 S-S per cell).
    Site index = ((cx*L + cy)*L + cz)*12 + basis.

    Sublattice labels: Fe=0, S=1.
"""

import numpy as np
from .base import LatticeData

# Sulfur parameter u for Wyckoff 8c position (pyrite FeS2 standard).
_U = 0.385

# Basis positions in fractional coordinates.
# Fe: 4a Wyckoff (FCC)
# S: 8c Wyckoff with parameter u
_BASIS = np.array([
    # Fe (basis 0-3)
    [0.0, 0.0, 0.0],                         # Fe0
    [0.5, 0.0, 0.5],                         # Fe1
    [0.0, 0.5, 0.5],                         # Fe2
    [0.5, 0.5, 0.0],                         # Fe3
    # S (basis 4-11), 8c positions
    [_U, _U, _U],                             # S0
    [0.5 - _U, 1 - _U, 0.5 + _U],           # S1
    [1 - _U, 0.5 + _U, 0.5 - _U],           # S2
    [0.5 + _U, 0.5 - _U, 1 - _U],           # S3
    [1 - _U, 1 - _U, 1 - _U],               # S4
    [0.5 + _U, _U, 0.5 - _U],               # S5
    [_U, 0.5 - _U, 0.5 + _U],               # S6
    [0.5 - _U, 0.5 + _U, _U],               # S7
])

# Fe -> S bond table.
# For each Fe basis atom (0-3), lists of (S_basis, (dcx, dcy, dcz)) giving
# the 6 nearest S neighbors with cell offsets.
# Fe-S distance = sqrt(u^2 + (1/2-u)^2 + (1/2-u)^2) ~ 0.418a.
_FE_S_BONDS = [
    # Fe0 at (0, 0, 0)
    [
        (5, (0, -1, -1)),   # S1 in cell (cx, cy-1, cz-1)
        (6, (-1, -1, 0)),   # S2 in cell (cx-1, cy-1, cz)
        (7, (-1, 0, -1)),   # S3 in cell (cx-1, cy, cz-1)
        (9, (-1, 0, 0)),    # S5 in cell (cx-1, cy, cz)
        (10, (0, 0, -1)),   # S6 in cell (cx, cy, cz-1)
        (11, (0, -1, 0)),   # S7 in cell (cx, cy-1, cz)
    ],
    # Fe1 at (1/2, 0, 1/2)
    [
        (4, (0, 0, 0)),     # S0
        (6, (0, -1, 0)),    # S2
        (7, (0, 0, 0)),     # S3
        (8, (0, -1, 0)),    # S4
        (10, (0, 0, 0)),    # S6
        (11, (0, -1, 0)),   # S7
    ],
    # Fe2 at (0, 1/2, 1/2)
    [
        (4, (0, 0, 0)),     # S0
        (5, (0, 0, 0)),     # S1
        (7, (-1, 0, 0)),    # S3
        (8, (-1, 0, 0)),    # S4
        (9, (-1, 0, 0)),    # S5
        (11, (0, 0, 0)),    # S7
    ],
    # Fe3 at (1/2, 1/2, 0)
    [
        (4, (0, 0, 0)),     # S0
        (5, (0, 0, -1)),    # S1
        (6, (0, 0, 0)),     # S2
        (8, (0, 0, -1)),    # S4
        (9, (0, 0, 0)),     # S5
        (10, (0, 0, -1)),   # S6
    ],
]

# S-S dimer bond table.
# Each S in basis 4-7 pairs with one S in basis 8-11 (inversion partners
# centered on the nearest Fe site). Created once per cell from lower basis.
_SS_DIMER_BONDS = [
    (4, 8, (0, 0, 0)),       # S0 -- S4, same cell
    (5, 9, (-1, 0, 1)),      # S1 -- S5, cell offset (-1, 0, +1)
    (6, 10, (0, 1, -1)),     # S2 -- S6, cell offset (0, +1, -1)
    (7, 11, (1, -1, 0)),     # S3 -- S7, cell offset (+1, -1, 0)
]


def build_pyrite(L: int, u: float = _U) -> LatticeData:
    """Build a pyrite lattice of linear size L (L x L x L unit cells).

    Args:
        L: Number of unit cells along each cubic axis. Must be >= 2.
        u: Sulfur Wyckoff parameter (default 0.385 for FeS2).

    Returns a LatticeData with:
        num_sites    = 12 * L^3
        num_edges    = 28 * L^3  (24 Fe-S + 4 S-S per cell)
        coordination = 6  (max, for Fe sites; S sites have 4)
        sublattice   = 0 for Fe, 1 for S
    """
    if L < 2:
        raise ValueError(f"L must be >= 2, got {L}")

    atoms_per_cell = 12
    bonds_per_cell = 28  # 4 Fe * 6 S-neighbors + 4 S-S dimers
    num_sites = atoms_per_cell * L * L * L
    num_edges = bonds_per_cell * L * L * L
    coordination = 6  # max degree (Fe sites)

    neighbors = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_of = np.full((num_sites, coordination), -1, dtype=np.int32)
    edge_sites = np.empty((num_edges, 2), dtype=np.int32)
    edge_weight = np.ones(num_edges, dtype=np.float64)
    sublattice = np.empty(num_sites, dtype=np.int8)
    num_neighbors_arr = np.empty(num_sites, dtype=np.int32)
    positions = np.empty((num_sites, 3), dtype=np.float64)

    # Rebuild basis if u is non-default
    basis = _BASIS.copy()
    if u != _U:
        basis[4] = [u, u, u]
        basis[5] = [0.5 - u, 1 - u, 0.5 + u]
        basis[6] = [1 - u, 0.5 + u, 0.5 - u]
        basis[7] = [0.5 + u, 0.5 - u, 1 - u]
        basis[8] = [1 - u, 1 - u, 1 - u]
        basis[9] = [0.5 + u, u, 0.5 - u]
        basis[10] = [u, 0.5 - u, 0.5 + u]
        basis[11] = [0.5 - u, 0.5 + u, u]

    def site_idx(cx, cy, cz, b):
        return ((cx * L + cy) * L + cz) * atoms_per_cell + b

    # Positions, sublattice, and num_neighbors
    for cx in range(L):
        for cy in range(L):
            for cz in range(L):
                for b in range(atoms_per_cell):
                    s = site_idx(cx, cy, cz, b)
                    positions[s] = np.array([cx, cy, cz], dtype=np.float64) + basis[b]
                    if b < 4:
                        sublattice[s] = 0   # Fe
                        num_neighbors_arr[s] = 6
                    else:
                        sublattice[s] = 1   # S
                        num_neighbors_arr[s] = 4

    # Build edges
    edge_idx = 0
    slot = np.zeros(num_sites, dtype=np.int32)

    for cx in range(L):
        for cy in range(L):
            for cz in range(L):
                # Fe-S bonds (24 per cell)
                for fe_basis in range(4):
                    fe_site = site_idx(cx, cy, cz, fe_basis)
                    for s_basis, (dcx, dcy, dcz) in _FE_S_BONDS[fe_basis]:
                        sx = (cx + dcx) % L
                        sy = (cy + dcy) % L
                        sz = (cz + dcz) % L
                        s_site = site_idx(sx, sy, sz, s_basis)

                        edge_sites[edge_idx] = [fe_site, s_site]

                        fe_slot = slot[fe_site]
                        neighbors[fe_site, fe_slot] = s_site
                        edge_of[fe_site, fe_slot] = edge_idx
                        slot[fe_site] += 1

                        s_slot = slot[s_site]
                        neighbors[s_site, s_slot] = fe_site
                        edge_of[s_site, s_slot] = edge_idx
                        slot[s_site] += 1

                        edge_idx += 1

                # S-S dimer bonds (4 per cell)
                for s1_basis, s2_basis, (dcx, dcy, dcz) in _SS_DIMER_BONDS:
                    s1_site = site_idx(cx, cy, cz, s1_basis)
                    sx = (cx + dcx) % L
                    sy = (cy + dcy) % L
                    sz = (cz + dcz) % L
                    s2_site = site_idx(sx, sy, sz, s2_basis)

                    edge_sites[edge_idx] = [s1_site, s2_site]

                    s1_slot = slot[s1_site]
                    neighbors[s1_site, s1_slot] = s2_site
                    edge_of[s1_site, s1_slot] = edge_idx
                    slot[s1_site] += 1

                    s2_slot = slot[s2_site]
                    neighbors[s2_site, s2_slot] = s1_site
                    edge_of[s2_site, s2_slot] = edge_idx
                    slot[s2_site] += 1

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
