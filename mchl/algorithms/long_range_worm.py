"""Long-range worm Monte Carlo with non-intersecting loop constraint.

Extends the simple worm algorithm for lattices with long-range bonds:
  - Weighted bond proposals via Walker's alias method (O(1) per step)
  - Metropolis-Hastings correction for non-uniform proposal distribution
  - Hard constraint: degree ≤ 2 at every site (loops never intersect)

The degree constraint means:
  - A site with degree 2 already has two loop segments passing through it;
    no further bonds can be added to it.
  - When proposing to add an edge (w, z): reject if degree[z] >= 2
    (and z is not the other defect — defects are allowed odd degree during
    the worm walk, but the constraint prevents loop crossings).
  - In an Eulerian configuration, every occupied site has degree exactly 2.

Weight factor in acceptance:
  For uniform proposals (short-range), the Metropolis ratio is just x * n^Δc.
  For weighted proposals from Walker alias:
    P_propose(w→z) = w_{wz} / W_w    where W_w = Σ_k w_{wk}
    P_propose(z→w) = w_{wz} / W_z
  The proposal ratio P(z→w)/P(w→z) = W_w / W_z cancels in the
  Metropolis-Hastings ratio for the edge weight, leaving:
    add:    min(1, x * w_e * n^Δc * W_w / W_z)
    remove: min(1, 1/(x * w_e * n^Δc) * W_z / W_w)
  where w_e = edge_weight[e] and W_i = proposal_weight[i].

  Actually, let's be more careful. The detailed balance condition for the
  O(n) loop model with edge weights is:
    π(A) ∝ Π_{e∈A} (x * w_e) * n^{c(A)}

  So the acceptance for flipping edge e is:
    add:    min(1, (x * w_e * n^Δc) * P_reverse / P_forward)
    remove: min(1, 1/(x * w_e * n^Δc) * P_forward / P_reverse)

  With the alias proposal: P_forward = w_e / W_w, P_reverse = w_e / W_z
    add:    min(1, x * w_e * n^Δc * (w_e/W_z) / (w_e/W_w))
          = min(1, x * w_e * n^Δc * W_w / W_z)
    remove: min(1, W_z / (x * w_e * n^Δc * W_w))
"""

import numpy as np
from numba import njit
from ..lattice.topology import bfs_connected, is_bridge
from ..simulation.state import flip_edge
from .simple_worm import _xorshift_uniform, _draw_randoms, seed_rng


@njit(cache=True)
def _alias_sample(alias_prob_i, alias_idx_i, nn, rng_state):
    """Sample a neighbor slot for site i using Walker's alias."""
    _r = np.empty(2)
    _draw_randoms(rng_state, _r)
    col = int(_r[0] * nn)
    if col >= nn:
        col = nn - 1
    if _r[1] < alias_prob_i[col]:
        return col
    else:
        return alias_idx_i[col]


@njit(cache=True)
def lr_worm_step(
    edge_config, degree,
    defect_u, defect_v,
    neighbors, num_neighbors, edge_of, edge_sites, edge_weight,
    alias_prob, alias_idx, proposal_weight,
    n, x,
    queue, visited,
    rng_state,
    max_degree,
):
    """One long-range worm step with degree constraint.

    max_degree: hard cap on site degree (2 for non-intersecting loops).

    Returns (defect_u, defect_v, bonds_delta, accepted).
    """
    # Draw random numbers via array (Numba 0.64 workaround)
    _r = np.empty(2)
    _draw_randoms(rng_state, _r)
    r0 = _r[0]
    r_accept = _r[1]

    # Pick active defect
    if r0 < 0.5:
        w = defect_u
        is_u = True
    else:
        w = defect_v
        is_u = False

    # Weighted neighbor proposal via alias (draws 2 randoms internally)
    nn_w = num_neighbors[w]
    k = _alias_sample(alias_prob[w], alias_idx[w], nn_w, rng_state)
    z = neighbors[w, k]
    e = edge_of[w, k]
    w_e = edge_weight[e]

    accepted = False
    bonds_delta = 0

    if edge_config[e] == 1:
        # ── Propose removal ──────────────────────────────────────────
        # Cyclomatic number change
        dc = 0
        if n != 1.0:
            bridge = is_bridge(
                edge_config, e, edge_sites,
                neighbors, num_neighbors, edge_of,
                queue, visited,
            )
            dc = -1 if bridge else 0

        # MH ratio: 1/(x * w_e * n^dc) * W_z / W_w
        W_w = proposal_weight[w]
        W_z = proposal_weight[z]
        if n == 0.0 and dc != 0:
            ratio = 0.0
        else:
            ratio = W_z / (x * w_e * (n ** dc) * W_w)
        if ratio > 1.0:
            ratio = 1.0

        if r_accept < ratio:
            flip_edge(edge_config, degree, e, edge_sites)
            bonds_delta = -1
            accepted = True

    else:
        # ── Propose addition ─────────────────────────────────────────
        # Degree constraint: z must not exceed max_degree after adding
        # Exception: z is the other defect (it already has odd degree
        # and will become even when the worm arrives)
        other_defect = defect_v if is_u else defect_u
        if degree[z] >= max_degree and z != other_defect:
            # Hard reject — would create loop intersection
            return defect_u, defect_v, 0, False

        # Also check w: adding the edge increases degree[w] too
        if degree[w] >= max_degree and w != other_defect:
            return defect_u, defect_v, 0, False

        # Cyclomatic number change
        dc = 0
        if n != 1.0:
            a = edge_sites[e, 0]
            b = edge_sites[e, 1]
            if degree[a] > 0 and degree[b] > 0:
                connected = bfs_connected(
                    edge_config, neighbors, num_neighbors, edge_of,
                    a, b, queue, visited,
                )
                dc = 1 if connected else 0

        # MH ratio: x * w_e * n^dc * W_w / W_z
        W_w = proposal_weight[w]
        W_z = proposal_weight[z]
        ratio = x * w_e * (n ** dc) * W_w / W_z
        if ratio > 1.0:
            ratio = 1.0

        if r_accept < ratio:
            flip_edge(edge_config, degree, e, edge_sites)
            bonds_delta = 1
            accepted = True

    # Move defect
    if accepted:
        if is_u:
            defect_u = z
        else:
            defect_v = z

    return defect_u, defect_v, bonds_delta, accepted


@njit(cache=True)
def lr_worm_sweep_until_eulerian(
    edge_config, degree,
    defect_u, defect_v,
    neighbors, num_neighbors, edge_of, edge_sites, edge_weight,
    alias_prob, alias_idx, proposal_weight,
    n, x,
    max_steps,
    queue, visited,
    rng_state,
    max_degree,
):
    """Run LR worm steps until Eulerian return.

    Returns (du, dv, num_bonds, return_time, accepted_count, total_count).
    """
    num_bonds = 0
    for e_idx in range(edge_config.shape[0]):
        num_bonds += edge_config[e_idx]

    accepted_count = 0
    total_count = 0

    # Initial move to create defects
    if defect_u == defect_v:
        w = defect_u
        nn_w = num_neighbors[w]
        k = _alias_sample(alias_prob[w], alias_idx[w], nn_w, rng_state)
        z = neighbors[w, k]
        e = edge_of[w, k]

        if edge_config[e] == 1:
            flip_edge(edge_config, degree, e, edge_sites)
            num_bonds -= 1
        else:
            # Check degree constraint before initial add
            can_add = True
            if degree[z] >= max_degree:
                can_add = False
            if degree[w] >= max_degree:
                can_add = False
            if can_add:
                flip_edge(edge_config, degree, e, edge_sites)
                num_bonds += 1
            else:
                # Try uniform pick until we find a feasible initial move
                found = False
                for trial in range(nn_w):
                    z2 = neighbors[w, trial]
                    e2 = edge_of[w, trial]
                    if edge_config[e2] == 1:
                        flip_edge(edge_config, degree, e2, edge_sites)
                        num_bonds -= 1
                        z = z2
                        found = True
                        break
                    elif degree[z2] < max_degree and degree[w] < max_degree:
                        flip_edge(edge_config, degree, e2, edge_sites)
                        num_bonds += 1
                        z = z2
                        found = True
                        break
                if not found:
                    # No feasible initial move — stay Eulerian
                    return defect_u, defect_v, num_bonds, 0, 0, 0

        defect_u = w
        defect_v = z
        accepted_count += 1
        total_count += 1

    for step in range(max_steps):
        defect_u, defect_v, bd, acc = lr_worm_step(
            edge_config, degree,
            defect_u, defect_v,
            neighbors, num_neighbors, edge_of, edge_sites, edge_weight,
            alias_prob, alias_idx, proposal_weight,
            n, x,
            queue, visited,
            rng_state,
            max_degree,
        )
        num_bonds += bd
        total_count += 1
        if acc:
            accepted_count += 1

        if defect_u == defect_v:
            break

    return defect_u, defect_v, num_bonds, total_count, accepted_count, total_count


@njit(cache=True)
def lr_run_sampling(
    edge_config, degree,
    neighbors, num_neighbors, edge_of, edge_sites, edge_weight,
    alias_prob, alias_idx, proposal_weight,
    n, x,
    num_samples, max_steps_per_sweep,
    queue, visited,
    rng_state,
    max_degree,
    bond_counts,
    return_times,
):
    """Run num_samples Eulerian-to-Eulerian sweeps with LR worm.

    Returns number of samples collected.
    """
    defect_u = np.int32(0)
    defect_v = np.int32(0)
    collected = 0

    for sample in range(num_samples):
        defect_u, defect_v, nb, rt, acc, tot = lr_worm_sweep_until_eulerian(
            edge_config, degree,
            defect_u, defect_v,
            neighbors, num_neighbors, edge_of, edge_sites, edge_weight,
            alias_prob, alias_idx, proposal_weight,
            n, x,
            max_steps_per_sweep,
            queue, visited,
            rng_state,
            max_degree,
        )
        if defect_u == defect_v:
            bond_counts[collected] = nb
            return_times[collected] = rt
            collected += 1

    return collected
