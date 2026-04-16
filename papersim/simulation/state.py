"""Worm configuration state — all plain arrays for Numba compatibility.

The worm state tracks:
- edge_config[e] ∈ {0,1}: which edges are occupied
- degree[i]: number of occupied edges incident to site i
- defect_u, defect_v: the two worm endpoints (u=v when Eulerian)
- num_bonds: total occupied edges = sum(edge_config)
"""

import numpy as np
from numba import njit


def init_state(num_sites: int, num_edges: int):
    """Create a blank worm state (empty configuration, Eulerian).

    Returns (edge_config, degree, defect_u, defect_v, num_bonds).
    """
    edge_config = np.zeros(num_edges, dtype=np.int8)
    degree = np.zeros(num_sites, dtype=np.int32)
    defect_u = np.int32(0)
    defect_v = np.int32(0)
    num_bonds = np.int32(0)
    return edge_config, degree, defect_u, defect_v, num_bonds


@njit(cache=True)
def flip_edge(
    edge_config: np.ndarray,
    degree: np.ndarray,
    edge_idx: int,
    edge_sites: np.ndarray,
) -> int:
    """Flip edge occupation and update degree. Returns +1 (added) or -1 (removed)."""
    a = edge_sites[edge_idx, 0]
    b = edge_sites[edge_idx, 1]
    if edge_config[edge_idx] == 0:
        edge_config[edge_idx] = 1
        degree[a] += 1
        degree[b] += 1
        return 1
    else:
        edge_config[edge_idx] = 0
        degree[a] -= 1
        degree[b] -= 1
        return -1


@njit(cache=True)
def compute_degree(edge_config: np.ndarray, edge_sites: np.ndarray, num_sites: int) -> np.ndarray:
    """Recompute degree array from scratch (for validation)."""
    degree = np.zeros(num_sites, dtype=np.int32)
    for e in range(edge_sites.shape[0]):
        if edge_config[e] == 1:
            degree[edge_sites[e, 0]] += 1
            degree[edge_sites[e, 1]] += 1
    return degree


@njit(cache=True)
def is_eulerian(degree: np.ndarray) -> bool:
    """Check if all vertices have even degree (Eulerian condition)."""
    for i in range(degree.shape[0]):
        if degree[i] % 2 != 0:
            return False
    return True
