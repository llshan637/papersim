"""Metropolis-Hastings single-spin-flip algorithm (Numba JIT).

Implements the standard Metropolis algorithm for classical spin models:
  - Ising: s_i in {-1, +1}, H = -J sum_{<ij>} s_i s_j
  - Potts: s_i in {0, 1, ..., q-1}, H = -J sum_{<ij>} delta(s_i, s_j)
  - Clock: theta_i in {2*pi*k/q : k=0,..,q-1}, H = -J sum cos(theta_i - theta_j)
  - XY: theta_i in [0, 2pi), H = -J sum_{<ij>} cos(theta_i - theta_j)

Transition: propose s_i -> s'_i, accept with min(1, exp(-beta * dE)).

Uses SplitMix64 PRNG (same as worm algorithm) for Numba compatibility.
"""

import numpy as np
from numba import njit


# ── SplitMix64 PRNG (copied from simple_worm for consistency) ──────────

@njit(cache=True)
def _splitmix64(state):
    state = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = state
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    z = z ^ (z >> np.uint64(31))
    return state, z


@njit(cache=True)
def _rand_float(state):
    state, z = _splitmix64(state)
    return state, (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _rand_int(state, n):
    state, z = _splitmix64(state)
    return state, int(z % np.uint64(n))


def seed_rng(seed: int = 42) -> np.uint64:
    return np.uint64(seed)


def _cast_rng(rng_state):
    """Ensure rng_state is np.uint64 (Numba returns Python int)."""
    return np.uint64(rng_state) if not isinstance(rng_state, np.uint64) else rng_state


def run_ising_sweeps(spins, beta, J, neighbors, num_neighbors, rng_state, n_sweeps):
    """Run multiple Ising Metropolis sweeps with proper rng type handling."""
    total_acc = 0
    for _ in range(n_sweeps):
        rng_state = np.uint64(rng_state)
        spins, rng_state, acc = ising_sweep(spins, beta, J, neighbors, num_neighbors, rng_state)
        total_acc += acc
    return spins, np.uint64(rng_state), total_acc


def run_potts_sweeps(spins, beta, J, q, neighbors, num_neighbors, rng_state, n_sweeps):
    """Run multiple Potts Metropolis sweeps with proper rng type handling."""
    total_acc = 0
    for _ in range(n_sweeps):
        rng_state = np.uint64(rng_state)
        spins, rng_state, acc = potts_sweep(spins, beta, J, q, neighbors, num_neighbors, rng_state)
        total_acc += acc
    return spins, np.uint64(rng_state), total_acc


def run_clock_sweeps(spins, beta, J, q, neighbors, num_neighbors, rng_state, n_sweeps):
    """Run multiple clock model Metropolis sweeps with proper rng type handling."""
    total_acc = 0
    for _ in range(n_sweeps):
        rng_state = np.uint64(rng_state)
        spins, rng_state, acc = clock_sweep(spins, beta, J, q, neighbors, num_neighbors, rng_state)
        total_acc += acc
    return spins, np.uint64(rng_state), total_acc


def run_xy_sweeps(angles, beta, J, neighbors, num_neighbors, rng_state, n_sweeps, delta_max=np.pi):
    """Run multiple XY Metropolis sweeps with proper rng type handling."""
    total_acc = 0
    for _ in range(n_sweeps):
        rng_state = np.uint64(rng_state)
        angles, rng_state, acc = xy_sweep(angles, beta, J, neighbors, num_neighbors, rng_state, delta_max)
        total_acc += acc
    return angles, np.uint64(rng_state), total_acc


# ── Ising model ─────────────────────────────────────────────────────────

@njit(cache=True)
def ising_sweep(
    spins, beta, J,
    neighbors, num_neighbors,
    rng_state,
):
    """One full Metropolis sweep over all sites for the Ising model.

    spins: (N,) int8, values in {-1, +1}
    beta: inverse temperature
    J: coupling constant (J > 0 ferromagnetic)
    neighbors: (N, max_z) int32
    num_neighbors: (N,) int32
    rng_state: uint64 PRNG state

    Returns updated (spins, rng_state, accepted_count).
    """
    N = spins.shape[0]
    accepted = 0

    for i in range(N):
        # Compute local field sum_j s_j for neighbors of i
        h_local = np.int32(0)
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            h_local += spins[j]

        # dE = 2 * J * s_i * h_local  (energy change upon flip)
        dE = 2.0 * J * spins[i] * h_local

        if dE <= 0.0:
            spins[i] = -spins[i]
            accepted += 1
        else:
            rng_state, r = _rand_float(rng_state)
            if r < np.exp(-beta * dE):
                spins[i] = -spins[i]
                accepted += 1

    return spins, np.uint64(rng_state), accepted


@njit(cache=True)
def ising_energy(spins, J, neighbors, num_neighbors):
    """Total Ising energy: H = -J sum_{<ij>} s_i s_j.

    Each bond counted once (sum over i, neighbor slots, divide by 2).
    """
    E = 0.0
    N = spins.shape[0]
    for i in range(N):
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            E -= J * spins[i] * spins[j]
    return E / 2.0  # each bond counted twice


@njit(cache=True)
def ising_magnetization(spins):
    """Total magnetization M = sum_i s_i."""
    M = np.int64(0)
    for i in range(spins.shape[0]):
        M += spins[i]
    return M


# ── q-state Potts model ─────────────────────────────────────────────────

@njit(cache=True)
def potts_sweep(
    spins, beta, J, q,
    neighbors, num_neighbors,
    rng_state,
):
    """One Metropolis sweep for q-state Potts model.

    spins: (N,) int32, values in {0, 1, ..., q-1}
    H = -J sum_{<ij>} delta(s_i, s_j)
    """
    N = spins.shape[0]
    accepted = 0

    for i in range(N):
        old_s = spins[i]
        # Propose new spin uniformly from {0..q-1} \ {old_s}
        rng_state, r = _rand_int(rng_state, q - 1)
        new_s = r if r < old_s else r + 1

        # Count aligned neighbors for old and new spin
        nn = num_neighbors[i]
        old_aligned = 0
        new_aligned = 0
        for k in range(nn):
            j = neighbors[i, k]
            if spins[j] == old_s:
                old_aligned += 1
            if spins[j] == new_s:
                new_aligned += 1

        dE = -J * (new_aligned - old_aligned)

        if dE <= 0.0:
            spins[i] = np.int32(new_s)
            accepted += 1
        else:
            rng_state, r = _rand_float(rng_state)
            if r < np.exp(-beta * dE):
                spins[i] = np.int32(new_s)
                accepted += 1

    return spins, np.uint64(rng_state), accepted


@njit(cache=True)
def potts_energy(spins, J, neighbors, num_neighbors):
    """Total Potts energy: H = -J sum_{<ij>} delta(s_i, s_j)."""
    E = 0.0
    N = spins.shape[0]
    for i in range(N):
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            if spins[i] == spins[j]:
                E -= J
    return E / 2.0


# ── q-state clock model ────────────────────────────────────────────────

@njit(cache=True)
def clock_sweep(
    spins, beta, J, q,
    neighbors, num_neighbors,
    rng_state,
):
    """One Metropolis sweep for the q-state clock model.

    spins: (N,) int32, values in {0, 1, ..., q-1} representing angle index
           Actual angle: theta_k = 2*pi*k/q
    H = -J sum_{<ij>} cos(2*pi*(s_i - s_j)/q)

    Unlike Potts (Kronecker delta), the clock model has a cosine interaction
    that respects rotational symmetry. For q=2 it reduces to Ising, for
    q -> infinity it approaches the continuous XY model. For q >= 5 on the
    square lattice, the model exhibits two BKT transitions.
    """
    N = spins.shape[0]
    accepted = 0
    two_pi_over_q = 2.0 * np.pi / q

    for i in range(N):
        old_s = spins[i]
        # Propose new spin uniformly from {0..q-1} \ {old_s}
        rng_state, r = _rand_int(rng_state, q - 1)
        new_s = r if r < old_s else r + 1

        # dE = -J * sum_j [cos(2pi(new_s - s_j)/q) - cos(2pi(old_s - s_j)/q)]
        dE = 0.0
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            sj = spins[j]
            dE -= J * (np.cos(two_pi_over_q * (new_s - sj))
                       - np.cos(two_pi_over_q * (old_s - sj)))

        if dE <= 0.0:
            spins[i] = np.int32(new_s)
            accepted += 1
        else:
            rng_state, r = _rand_float(rng_state)
            if r < np.exp(-beta * dE):
                spins[i] = np.int32(new_s)
                accepted += 1

    return spins, np.uint64(rng_state), accepted


@njit(cache=True)
def clock_energy(spins, J, q, neighbors, num_neighbors):
    """Total clock energy: H = -J sum_{<ij>} cos(2*pi*(s_i - s_j)/q)."""
    E = 0.0
    N = spins.shape[0]
    two_pi_over_q = 2.0 * np.pi / q
    for i in range(N):
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            E -= J * np.cos(two_pi_over_q * (spins[i] - spins[j]))
    return E / 2.0  # each bond counted twice


@njit(cache=True)
def clock_magnetization(spins, q):
    """Clock model magnetization |m| = |sum_i exp(i*2pi*s_i/q)| / N."""
    Mx = 0.0
    My = 0.0
    two_pi_over_q = 2.0 * np.pi / q
    for i in range(spins.shape[0]):
        theta = two_pi_over_q * spins[i]
        Mx += np.cos(theta)
        My += np.sin(theta)
    N = spins.shape[0]
    return np.sqrt(Mx * Mx + My * My) / N


# ── XY model ────────────────────────────────────────────────────────────

@njit(cache=True)
def xy_sweep(
    angles, beta, J,
    neighbors, num_neighbors,
    rng_state,
    delta_max=np.pi,
):
    """One Metropolis sweep for the classical XY model.

    angles: (N,) float64, values in [0, 2*pi)
    H = -J sum_{<ij>} cos(theta_i - theta_j)
    delta_max: maximum angle change in proposal
    """
    N = angles.shape[0]
    accepted = 0
    two_pi = 2.0 * np.pi

    for i in range(N):
        old_theta = angles[i]
        # Propose: theta_i + uniform(-delta_max, delta_max)
        rng_state, r = _rand_float(rng_state)
        new_theta = old_theta + delta_max * (2.0 * r - 1.0)
        # Wrap to [0, 2pi)
        new_theta = new_theta % two_pi

        # dE = -J * sum_j [cos(new - theta_j) - cos(old - theta_j)]
        dE = 0.0
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            dE -= J * (np.cos(new_theta - angles[j]) - np.cos(old_theta - angles[j]))

        if dE <= 0.0:
            angles[i] = new_theta
            accepted += 1
        else:
            rng_state, r = _rand_float(rng_state)
            if r < np.exp(-beta * dE):
                angles[i] = new_theta
                accepted += 1

    return angles, np.uint64(rng_state), accepted


@njit(cache=True)
def xy_energy(angles, J, neighbors, num_neighbors):
    """Total XY energy: H = -J sum_{<ij>} cos(theta_i - theta_j)."""
    E = 0.0
    N = angles.shape[0]
    for i in range(N):
        nn = num_neighbors[i]
        for k in range(nn):
            j = neighbors[i, k]
            E -= J * np.cos(angles[i] - angles[j])
    return E / 2.0


@njit(cache=True)
def xy_magnetization(angles):
    """XY magnetization vector (Mx, My) = sum_i (cos theta_i, sin theta_i)."""
    Mx = 0.0
    My = 0.0
    for i in range(angles.shape[0]):
        Mx += np.cos(angles[i])
        My += np.sin(angles[i])
    return Mx, My
