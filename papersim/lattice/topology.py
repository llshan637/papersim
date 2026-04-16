"""Graph topology utilities for worm Monte Carlo (Numba JIT).

All functions take pre-allocated workspace arrays to avoid
heap allocation inside hot loops.
"""

import numpy as np
from numba import njit, int32, int8, boolean


@njit(cache=True)
def bfs_connected(
    edge_config: np.ndarray,   # (num_edges,) int8
    neighbors: np.ndarray,     # (num_sites, max_nbr) int32
    num_neighbors: np.ndarray, # (num_sites,) int32
    edge_of: np.ndarray,       # (num_sites, max_nbr) int32
    start: int,
    target: int,
    queue: np.ndarray,         # (num_sites,) int32 workspace
    visited: np.ndarray,       # (num_sites,) int8 workspace
) -> bool:
    """BFS on occupied edges only. Returns True if target reachable from start.

    Workspace arrays `queue` and `visited` are zeroed internally.
    """
    N = visited.shape[0]
    for i in range(N):
        visited[i] = 0

    if start == target:
        return True

    visited[start] = 1
    queue[0] = start
    head = 0
    tail = 1

    while head < tail:
        u = queue[head]
        head += 1
        nn = num_neighbors[u]
        for k in range(nn):
            v = neighbors[u, k]
            e = edge_of[u, k]
            if edge_config[e] == 1 and visited[v] == 0:
                if v == target:
                    return True
                visited[v] = 1
                queue[tail] = v
                tail += 1

    return False


@njit(cache=True)
def is_bridge(
    edge_config: np.ndarray,   # (num_edges,) int8
    edge_idx: int,
    edge_sites: np.ndarray,    # (num_edges, 2) int32
    neighbors: np.ndarray,     # (num_sites, max_nbr) int32
    num_neighbors: np.ndarray, # (num_sites,) int32
    edge_of: np.ndarray,       # (num_sites, max_nbr) int32
    queue: np.ndarray,         # workspace
    visited: np.ndarray,       # workspace
) -> bool:
    """Check if edge edge_idx is a bridge in the occupied subgraph.

    A bridge is an edge whose removal disconnects its endpoints.
    Temporarily removes the edge, runs BFS, then restores it.
    """
    if edge_config[edge_idx] == 0:
        return False

    a = edge_sites[edge_idx, 0]
    b = edge_sites[edge_idx, 1]

    # Temporarily remove
    edge_config[edge_idx] = 0
    connected = bfs_connected(
        edge_config, neighbors, num_neighbors, edge_of,
        a, b, queue, visited,
    )
    # Restore
    edge_config[edge_idx] = 1

    return not connected


@njit(cache=True)
def count_components(
    edge_config: np.ndarray,   # (num_edges,) int8
    neighbors: np.ndarray,     # (num_sites, max_nbr) int32
    num_neighbors: np.ndarray, # (num_sites,) int32
    edge_of: np.ndarray,       # (num_sites, max_nbr) int32
    degree: np.ndarray,        # (num_sites,) int32
    queue: np.ndarray,         # workspace
    visited: np.ndarray,       # workspace
) -> int:
    """Count connected components in the occupied subgraph.

    Only sites with degree > 0 participate (isolated sites are not loops).
    """
    N = visited.shape[0]
    for i in range(N):
        visited[i] = 0

    num_comp = 0
    for start in range(N):
        if degree[start] == 0 or visited[start] == 1:
            continue
        # BFS from start
        num_comp += 1
        visited[start] = 1
        queue[0] = start
        head = 0
        tail = 1
        while head < tail:
            u = queue[head]
            head += 1
            nn = num_neighbors[u]
            for k in range(nn):
                v = neighbors[u, k]
                e = edge_of[u, k]
                if edge_config[e] == 1 and visited[v] == 0:
                    visited[v] = 1
                    queue[tail] = v
                    tail += 1

    return num_comp


@njit(cache=True)
def component_sizes(
    edge_config: np.ndarray,
    neighbors: np.ndarray,
    num_neighbors: np.ndarray,
    edge_of: np.ndarray,
    degree: np.ndarray,
    queue: np.ndarray,
    visited: np.ndarray,
    sizes: np.ndarray,         # (num_sites,) int32 workspace — filled with component sizes
) -> int:
    """Find connected components and their sizes (measured in edge count).

    Returns the number of components.  sizes[:n_comp] contains the
    edge count of each component.
    """
    N = visited.shape[0]
    for i in range(N):
        visited[i] = 0

    n_comp = 0
    for start in range(N):
        if degree[start] == 0 or visited[start] == 1:
            continue

        visited[start] = 1
        queue[0] = start
        head = 0
        tail = 1
        comp_edges = 0

        while head < tail:
            u = queue[head]
            head += 1
            nn = num_neighbors[u]
            for k in range(nn):
                v = neighbors[u, k]
                e = edge_of[u, k]
                if edge_config[e] == 1:
                    # Count each edge once (when seen from the lower-index endpoint)
                    if u < v:
                        comp_edges += 1
                    if visited[v] == 0:
                        visited[v] = 1
                        queue[tail] = v
                        tail += 1

        sizes[n_comp] = comp_edges
        n_comp += 1

    return n_comp
