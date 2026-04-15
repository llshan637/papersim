"""Wolff single-cluster algorithm for the Ising model (Numba JIT).

Dramatically reduces critical slowing down near Tc by flipping
entire correlated clusters in one step.

Algorithm:
    1. Pick random seed site i.
    2. Build cluster by adding neighbors j with probability
       P_add = 1 - exp(-2*beta*J) if s_j = s_seed.
    3. Flip entire cluster.

The algorithm satisfies detailed balance and has dynamic critical
exponent z ~ 0.25 (vs z ~ 2 for Metropolis).

Uses SplitMix64 PRNG for Numba compatibility.
"""

import numpy as np
from numba import njit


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


@njit(cache=True)
def wolff_step(
    spins, beta, J,
    neighbors, num_neighbors,
    rng_state,
    stack, in_cluster,
):
    """Execute one Wolff cluster flip for the Ising model.

    spins: (N,) int8, values in {-1, +1}
    beta: inverse temperature
    J: coupling constant (J > 0)
    stack: (N,) int32, pre-allocated workspace
    in_cluster: (N,) bool, pre-allocated workspace

    Returns (spins, rng_state, cluster_size).
    """
    N = spins.shape[0]
    p_add = 1.0 - np.exp(-2.0 * beta * J)

    # Clear cluster marker
    for i in range(N):
        in_cluster[i] = False

    # Pick random seed
    rng_state, seed = _rand_int(rng_state, N)
    s_seed = spins[seed]

    # BFS cluster growth
    in_cluster[seed] = True
    stack[0] = seed
    stack_top = 1
    cluster_size = 1

    while stack_top > 0:
        stack_top -= 1
        site = stack[stack_top]

        nn = num_neighbors[site]
        for k in range(nn):
            j = neighbors[site, k]
            if not in_cluster[j] and spins[j] == s_seed:
                rng_state, r = _rand_float(rng_state)
                if r < p_add:
                    in_cluster[j] = True
                    stack[stack_top] = j
                    stack_top += 1
                    cluster_size += 1

    # Flip the cluster
    for i in range(N):
        if in_cluster[i]:
            spins[i] = -spins[i]

    return spins, np.uint64(rng_state), cluster_size


@njit(cache=True)
def wolff_sweep(
    spins, beta, J,
    neighbors, num_neighbors,
    rng_state,
    stack, in_cluster,
    num_clusters=1,
):
    """Execute multiple Wolff cluster flips (one 'sweep').

    For Wolff, one 'sweep' = enough cluster flips to visit ~N sites.
    With num_clusters=1, the caller should adjust based on cluster size.

    Returns (spins, rng_state, total_cluster_sizes).
    """
    total_size = 0
    for _ in range(num_clusters):
        spins, rng_state, cs = wolff_step(
            spins, beta, J,
            neighbors, num_neighbors,
            rng_state, stack, in_cluster,
        )
        total_size += cs
    return spins, np.uint64(rng_state), total_size


def run_wolff_steps(spins, beta, J, neighbors, num_neighbors, rng_state,
                    stack, in_cluster, n_steps):
    """Run multiple Wolff cluster flips with proper rng type handling."""
    total_size = 0
    for _ in range(n_steps):
        rng_state = np.uint64(rng_state)
        spins, rng_state, cs = wolff_step(
            spins, beta, J, neighbors, num_neighbors,
            rng_state, stack, in_cluster,
        )
        total_size += cs
    return spins, np.uint64(rng_state), total_size
