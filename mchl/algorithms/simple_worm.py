"""Algorithm 1: Simple worm Monte Carlo for finite x (Numba JIT).

Implements the worm algorithm from Liu, Deng, Garoni (Nucl. Phys. B 846, 2011)
for the O(n) loop model on bipartite cubic graphs.

State space S(G) = { (A, u, v) : A ⊆ E(G), every vertex has even degree
                     except possibly u and v which may have odd degree }.

When u = v the configuration is Eulerian and measurements are taken.

Transition rule (one worm step):
    1. Pick active defect w ∈ {u, v} uniformly at random.
    2. Pick neighbor z of w uniformly at random.
    3. Let e = edge(w, z).
    4. If e ∈ A (occupied):
         Remove e.  Accept with probability min(1, 1/(x * n^{Δc})).
    5. If e ∉ A (vacant):
         Add e.  Accept with probability min(1, x * n^{Δc}).

    Δc = change in cyclomatic number of A upon flipping e.
        - If n = 1, Δc doesn't matter (acceptance is just x or 1/x).
        - Otherwise Δc ∈ {-1, 0, +1} determined by bridge/creates-cycle logic.
        - When removing an occupied edge: Δc = -1 if bridge, else 0.
        - When adding a vacant edge: Δc = +1 if both endpoints in same
          component, else 0.

    After acceptance, move defect w to z.
"""

import numpy as np
from numba import njit
from ..lattice.topology import bfs_connected, is_bridge
from ..simulation.state import flip_edge


@njit(cache=True)
def _cyclomatic_delta_remove(
    edge_config, edge_idx, edge_sites,
    neighbors, num_neighbors, edge_of,
    queue, visited,
    n,
) -> int:
    """Δc when removing an occupied edge. Returns -1 (bridge) or 0."""
    if n == 1.0:
        return 0  # n^Δc = 1 always, skip expensive check
    bridge = is_bridge(
        edge_config, edge_idx, edge_sites,
        neighbors, num_neighbors, edge_of,
        queue, visited,
    )
    return -1 if bridge else 0


@njit(cache=True)
def _cyclomatic_delta_add(
    edge_config, edge_idx, edge_sites,
    neighbors, num_neighbors, edge_of,
    degree,
    queue, visited,
    n,
) -> int:
    """Δc when adding a vacant edge. Returns +1 (creates cycle) or 0."""
    if n == 1.0:
        return 0
    a = edge_sites[edge_idx, 0]
    b = edge_sites[edge_idx, 1]
    # If either endpoint has degree 0 in the occupied subgraph,
    # adding this edge cannot create a cycle.
    if degree[a] == 0 or degree[b] == 0:
        return 0
    # Check if a and b are already connected via occupied edges
    connected = bfs_connected(
        edge_config, neighbors, num_neighbors, edge_of,
        a, b, queue, visited,
    )
    return 1 if connected else 0


@njit(cache=True)
def worm_step(
    edge_config, degree,
    defect_u, defect_v,
    neighbors, num_neighbors, edge_of, edge_sites,
    n, x,
    queue, visited,
    rng_state,
) -> tuple:
    """Execute one worm step. Returns (defect_u, defect_v, num_bonds_delta, accepted).

    rng_state: length-1 int64 array (SplitMix64 state).
    """
    # Draw all random numbers up front via array (Numba 0.64 workaround)
    _r = np.empty(3)
    _draw_randoms(rng_state, _r)
    r0 = _r[0]
    r1 = _r[1]
    r2 = _r[2]

    # Pick active defect
    if r0 < 0.5:
        w = defect_u
        is_u = True
    else:
        w = defect_v
        is_u = False

    # Pick random neighbor of w
    nn = num_neighbors[w]
    k = int(r1 * nn)
    if k >= nn:
        k = nn - 1
    z = neighbors[w, k]
    e = edge_of[w, k]

    accepted = False
    bonds_delta = 0

    if edge_config[e] == 1:
        # Propose removal
        dc = _cyclomatic_delta_remove(
            edge_config, e, edge_sites,
            neighbors, num_neighbors, edge_of,
            queue, visited, n,
        )
        # Accept with min(1, 1/(x * n^dc))
        if n == 0.0 and dc != 0:
            # n=0: 0^(-1)=inf → ratio=0 (never remove bridges)
            ratio = 0.0
        else:
            ratio = 1.0 / (x * (n ** dc))
        if r2 < ratio:
            flip_edge(edge_config, degree, e, edge_sites)
            bonds_delta = -1
            accepted = True
    else:
        # Propose addition
        dc = _cyclomatic_delta_add(
            edge_config, e, edge_sites,
            neighbors, num_neighbors, edge_of,
            degree, queue, visited, n,
        )
        # Accept with min(1, x * n^dc)
        ratio = x * (n ** dc)
        if r2 < ratio:
            flip_edge(edge_config, degree, e, edge_sites)
            bonds_delta = 1
            accepted = True

    # Move defect to z if accepted
    if accepted:
        if is_u:
            defect_u = z
        else:
            defect_v = z

    return defect_u, defect_v, bonds_delta, accepted


@njit(cache=True)
def worm_sweep_until_eulerian(
    edge_config, degree,
    defect_u, defect_v,
    neighbors, num_neighbors, edge_of, edge_sites,
    n, x,
    max_steps,
    queue, visited,
    rng_state,
) -> tuple:
    """Run worm steps until the configuration returns to Eulerian (u == v).

    Assumes we start from Eulerian. First creates defects, then runs
    until they annihilate.

    Returns (defect_u, defect_v, num_bonds, total_steps, return_time).
    return_time = number of steps from defect creation to annihilation.
    """
    num_bonds = 0
    for e in range(edge_config.shape[0]):
        num_bonds += edge_config[e]

    # If starting Eulerian, make initial move to create defects
    if defect_u == defect_v:
        # Pick the defect site, pick a neighbor, force-add or force-remove
        w = defect_u
        nn = num_neighbors[w]
        r = _xorshift_uniform(rng_state)
        k = int(r * nn)
        if k >= nn:
            k = nn - 1
        z = neighbors[w, k]
        e = edge_of[w, k]

        if edge_config[e] == 1:
            flip_edge(edge_config, degree, e, edge_sites)
            num_bonds -= 1
        else:
            flip_edge(edge_config, degree, e, edge_sites)
            num_bonds += 1

        # Split defects
        defect_u = w
        defect_v = z

    return_time = 0
    for step in range(max_steps):
        defect_u, defect_v, bd, accepted = worm_step(
            edge_config, degree,
            defect_u, defect_v,
            neighbors, num_neighbors, edge_of, edge_sites,
            n, x,
            queue, visited,
            rng_state,
        )
        num_bonds += bd
        return_time += 1

        if defect_u == defect_v:
            break

    return defect_u, defect_v, num_bonds, return_time


@njit(cache=True)
def run_worm_sampling(
    edge_config, degree,
    neighbors, num_neighbors, edge_of, edge_sites,
    n, x,
    num_samples, max_steps_per_sweep,
    queue, visited,
    rng_state,
    bond_counts,       # (num_samples,) output: bond count at each Eulerian return
    return_times,      # (num_samples,) output: worm return time
) -> int:
    """Run num_samples Eulerian-to-Eulerian sweeps, recording observables.

    Returns the number of samples actually collected (may be < num_samples
    if max_steps_per_sweep is hit).
    """
    defect_u = np.int32(0)
    defect_v = np.int32(0)
    collected = 0

    for sample in range(num_samples):
        defect_u, defect_v, nb, rt = worm_sweep_until_eulerian(
            edge_config, degree,
            defect_u, defect_v,
            neighbors, num_neighbors, edge_of, edge_sites,
            n, x,
            max_steps_per_sweep,
            queue, visited,
            rng_state,
        )
        if defect_u == defect_v:
            bond_counts[collected] = nb
            return_times[collected] = rt
            collected += 1
        else:
            # Did not return to Eulerian within max_steps — skip
            # but keep the state for the next attempt
            pass

    return collected


@njit(cache=True)
def worm_sweep_with_stats(
    edge_config, degree,
    defect_u, defect_v,
    neighbors, num_neighbors, edge_of, edge_sites,
    n, x,
    max_steps,
    queue, visited,
    rng_state,
) -> tuple:
    """Like worm_sweep_until_eulerian but also counts accepted/total steps.

    Returns (defect_u, defect_v, num_bonds, return_time, accepted_count, total_count).
    """
    num_bonds = 0
    for e in range(edge_config.shape[0]):
        num_bonds += edge_config[e]

    accepted_count = 0
    total_count = 0

    if defect_u == defect_v:
        w = defect_u
        nn = num_neighbors[w]
        r = _xorshift_uniform(rng_state)
        k = int(r * nn)
        if k >= nn:
            k = nn - 1
        z = neighbors[w, k]
        e = edge_of[w, k]
        if edge_config[e] == 1:
            flip_edge(edge_config, degree, e, edge_sites)
            num_bonds -= 1
        else:
            flip_edge(edge_config, degree, e, edge_sites)
            num_bonds += 1
        defect_u = w
        defect_v = z
        accepted_count += 1
        total_count += 1

    for step in range(max_steps):
        defect_u, defect_v, bd, accepted = worm_step(
            edge_config, degree,
            defect_u, defect_v,
            neighbors, num_neighbors, edge_of, edge_sites,
            n, x,
            queue, visited,
            rng_state,
        )
        num_bonds += bd
        total_count += 1
        if accepted:
            accepted_count += 1

        if defect_u == defect_v:
            break

    return defect_u, defect_v, num_bonds, total_count, accepted_count, total_count


# ---- SplitMix64 PRNG (Numba-compatible, no pair correlation) ----
#
# IMPORTANT: Numba 0.64 has a JIT bug where calling a state-mutating
# function multiple times with results stored in separate local variables
# returns 0 for the 2nd+ calls.  Work around this by drawing random
# numbers into an array via _draw_randoms(), then unpacking.

@njit(cache=True)
def seed_rng(seed: int) -> np.ndarray:
    """Initialize SplitMix64 state from a single seed."""
    state = np.empty(1, dtype=np.int64)
    state[0] = np.int64(seed)
    return state


@njit(cache=True)
def _splitmix_next(state: np.ndarray) -> np.int64:
    """One step of SplitMix64. Returns mixed int64."""
    state[0] = state[0] + np.int64(-7046029254386353131)  # 0x9E3779B97F4A7C15
    z = state[0]
    z = (z ^ (z >> np.int64(30))) * np.int64(-4658895280553007687)  # 0xBF58476D1CE4E5B9
    z = (z ^ (z >> np.int64(27))) * np.int64(-7723592293110705685)  # 0x94D049BB133111EB
    z = z ^ (z >> np.int64(31))
    return z


@njit(cache=True)
def _xorshift_uniform(state: np.ndarray) -> float:
    """Uniform float in [0, 1).  Safe for single-draw call sites."""
    v = _splitmix_next(state)
    # Mask to lower 53 bits (clears sign bit → always non-negative)
    bits = v & np.int64(9007199254740991)   # 2^53 - 1
    return float(bits) * (1.0 / 9007199254740992.0)  # / 2^53


@njit(cache=True)
def _draw_randoms(state: np.ndarray, out: np.ndarray) -> None:
    """Draw len(out) uniform floats into *out*.

    Uses a loop to work around Numba 0.64 CSE bug that returns 0
    for repeated calls to _xorshift_uniform in the same function.
    """
    for i in range(out.shape[0]):
        v = _splitmix_next(state)
        bits = v & np.int64(9007199254740991)
        out[i] = float(bits) * (1.0 / 9007199254740992.0)
