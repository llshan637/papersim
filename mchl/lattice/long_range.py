"""Long-range lattice builder: adds power-law bonds to any base lattice.

For interactions J(r) ~ 1/r^{2+σ}, generates all distinct bond
displacements on the periodic torus and assigns coupling weights.

Includes Walker's alias method tables for O(1) weighted neighbor
sampling in the worm algorithm.
"""

import numpy as np
from numba import njit
from .base import LatticeData


def build_long_range_lattice(
    base: LatticeData,
    sigma: float,
    cutoff_frac: float = 0.5,
    include_short_range: bool = True,
) -> LatticeData:
    """Augment a base lattice with long-range power-law bonds.

    Parameters
    ----------
    base : LatticeData
        Short-range lattice (e.g. honeycomb).
    sigma : float
        Power-law exponent: J(r) = 1/r^{d+σ} where d=2.
    cutoff_frac : float
        Maximum bond distance as fraction of half the box diagonal.
        0.5 means bonds up to L/2 (default, captures all distinct
        displacements on the torus).
    include_short_range : bool
        If True, keep the original short-range bonds alongside
        long-range ones.  If False, only long-range bonds.

    Returns
    -------
    LatticeData with all bonds and pre-computed edge_weight = J(r).
    """
    N = base.num_sites
    pos = base.positions  # (N, 2)

    # Determine box size from positions for PBC wrapping
    box_x = np.max(pos[:, 0]) - np.min(pos[:, 0])
    box_y = np.max(pos[:, 1]) - np.min(pos[:, 1])
    # Add lattice spacing to get the full periodic box
    # Estimate spacing from nearest-neighbor distance
    min_dist = np.inf
    for k in range(base.num_neighbors[0]):
        j = base.neighbors[0, k]
        dx = pos[j, 0] - pos[0, 0]
        dy = pos[j, 1] - pos[0, 1]
        d = np.sqrt(dx * dx + dy * dy)
        if d < min_dist:
            min_dist = d
    box_x += min_dist
    box_y += min_dist

    half_bx = box_x / 2.0
    half_by = box_y / 2.0
    diag_half = np.sqrt(half_bx**2 + half_by**2)
    r_cut = cutoff_frac * diag_half * 2.0  # cutoff distance

    # Build existing short-range bond set for dedup
    sr_bonds = set()
    if include_short_range:
        for e in range(base.num_edges):
            a, b = int(base.edge_sites[e, 0]), int(base.edge_sites[e, 1])
            sr_bonds.add((min(a, b), max(a, b)))

    # Generate all long-range bonds (i < j to avoid duplicates)
    lr_edges = []  # (i, j, weight, distance)
    for i in range(N):
        for j in range(i + 1, N):
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            # Minimum image convention (PBC)
            dx -= box_x * np.round(dx / box_x)
            dy -= box_y * np.round(dy / box_y)
            r = np.sqrt(dx * dx + dy * dy)
            if r < 1e-12 or r > r_cut:
                continue
            pair = (i, j)
            if pair in sr_bonds:
                continue  # skip short-range bonds (handled separately)
            w = 1.0 / r ** (2.0 + sigma)
            lr_edges.append((i, j, w, r))

    # Combine short-range + long-range edges
    total_sr = base.num_edges if include_short_range else 0
    total_lr = len(lr_edges)
    num_edges = total_sr + total_lr

    # Count neighbors per site
    nbr_count = np.zeros(N, dtype=np.int32)
    if include_short_range:
        nbr_count[:] = base.num_neighbors[:]
    for i, j, w, r in lr_edges:
        nbr_count[i] += 1
        nbr_count[j] += 1

    max_nbr = int(np.max(nbr_count))

    # Allocate arrays
    neighbors = np.full((N, max_nbr), -1, dtype=np.int32)
    edge_of = np.full((N, max_nbr), -1, dtype=np.int32)
    edge_sites = np.empty((num_edges, 2), dtype=np.int32)
    edge_weight = np.empty(num_edges, dtype=np.float64)
    sublattice = base.sublattice.copy()
    num_neighbors = np.zeros(N, dtype=np.int32)
    positions = base.positions.copy()

    # Fill short-range edges first
    if include_short_range:
        for e in range(base.num_edges):
            a, b = base.edge_sites[e]
            edge_sites[e, 0] = a
            edge_sites[e, 1] = b
            edge_weight[e] = base.edge_weight[e]

        for i in range(N):
            nn = base.num_neighbors[i]
            neighbors[i, :nn] = base.neighbors[i, :nn]
            edge_of[i, :nn] = base.edge_of[i, :nn]
            num_neighbors[i] = nn

    # Fill long-range edges
    for idx, (i, j, w, r) in enumerate(lr_edges):
        e = total_sr + idx
        edge_sites[e, 0] = i
        edge_sites[e, 1] = j
        edge_weight[e] = w

        slot_i = num_neighbors[i]
        neighbors[i, slot_i] = j
        edge_of[i, slot_i] = e
        num_neighbors[i] += 1

        slot_j = num_neighbors[j]
        neighbors[j, slot_j] = i
        edge_of[j, slot_j] = e
        num_neighbors[j] += 1

    lat = LatticeData(
        num_sites=N,
        num_edges=num_edges,
        coordination=max_nbr,
        neighbors=neighbors,
        edge_of=edge_of,
        edge_sites=edge_sites,
        edge_weight=edge_weight,
        sublattice=sublattice,
        num_neighbors=num_neighbors,
        positions=positions,
    )
    return lat


# ── Walker's Alias Method (Numba-compatible) ─────────────────────────

def build_alias_tables(lat: LatticeData):
    """Build per-site Walker alias tables for weighted neighbor sampling.

    Returns (alias_prob, alias_idx, proposal_weight):
        alias_prob[i, :] : (max_nbr,) float64, threshold probabilities
        alias_idx[i, :]  : (max_nbr,) int32, alias indices
        proposal_weight[i] : float64, sum of weights for site i
                             (needed in Metropolis-Hastings correction)
    """
    N = lat.num_sites
    Z = lat.coordination
    alias_prob = np.ones((N, Z), dtype=np.float64)
    alias_idx = np.arange(Z, dtype=np.int32)[np.newaxis, :].repeat(N, axis=0)
    proposal_weight = np.zeros(N, dtype=np.float64)

    for i in range(N):
        nn = lat.num_neighbors[i]
        if nn == 0:
            continue

        # Collect weights for this site's neighbors
        weights = np.zeros(nn, dtype=np.float64)
        for k in range(nn):
            e = lat.edge_of[i, k]
            weights[k] = lat.edge_weight[e]

        total_w = np.sum(weights)
        proposal_weight[i] = total_w

        # Normalized probabilities * nn (Vose's algorithm)
        prob = weights * nn / total_w
        small = []
        large = []
        for k in range(nn):
            if prob[k] < 1.0:
                small.append(k)
            else:
                large.append(k)

        ap = np.ones(nn, dtype=np.float64)
        ai = np.arange(nn, dtype=np.int32)

        while small and large:
            l = small.pop()
            g = large.pop()
            ap[l] = prob[l]
            ai[l] = g
            prob[g] = prob[g] - (1.0 - prob[l])
            if prob[g] < 1.0:
                small.append(g)
            else:
                large.append(g)

        # Fill remaining (numerical stability)
        for k in large:
            ap[k] = 1.0
        for k in small:
            ap[k] = 1.0

        alias_prob[i, :nn] = ap
        alias_idx[i, :nn] = ai

    return alias_prob, alias_idx, proposal_weight


@njit(cache=True)
def alias_sample(alias_prob, alias_idx, num_neighbors_i, r1, r2):
    """O(1) weighted sample from site i's neighbor list.

    Returns the neighbor slot index k (0..num_neighbors_i-1).
    """
    nn = num_neighbors_i
    col = int(r1 * nn)
    if col >= nn:
        col = nn - 1
    if r2 < alias_prob[col]:
        return col
    else:
        return alias_idx[col]
