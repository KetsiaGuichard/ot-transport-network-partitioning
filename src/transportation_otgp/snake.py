"""Snake-based representations for graph partitioning workflows.
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm


def neighbors(graph, node_ids):
    """Return the set of neighbors of a collection of nodes that are not already included.

    Args:
        graph: Graph-like object exposing a ``neighbors`` method.
        node_ids: Iterable of node identifiers in the current snake.

    Returns:
        A list of candidate nodes that can expand the current snake.
    """
    node_set = set(node_ids)
    result = set()
    for node in node_ids:
        for neighbor in graph.neighbors(node):
            if neighbor not in node_set:
                result.add(neighbor)
    return list(result)


def find_best_candidate(distance_matrix, indices_candidates, indices_ref):
    """Select the candidate with the smallest summed distance to the current reference nodes.

    Args:
        distance_matrix: Square distance matrix indexed by node order.
        indices_candidates: Candidate node indices to consider.
        indices_ref: Reference node indices already present in the snake.

    Returns:
        The index of the best candidate node in the original ordering.
    """
    submatrix = distance_matrix[np.ix_(indices_ref, indices_candidates)]
    sums = submatrix.sum(axis=0)
    argmin_index = np.argmin(sums)
    best_index = indices_candidates[argmin_index]
    return best_index


def snake(graph, attributes_distance, sorted_ids, length_max=None):
    """Build one snake per graph node by greedily extending the path with the closest candidate.

    Args:
        graph: Graph whose nodes are used as starting points for snake construction.
        attributes_distance: Distance matrix used to select the next node.
        sorted_ids: Ordered list of node identifiers matching the distance matrix rows.
        length_max: Maximum allowed length for each snake.

    Returns:
        A dictionary mapping each starting node to its snake path.
    """
    nodes = list(graph.nodes())
    length_max = min(len(nodes), length_max)
    snakes = {}

    id_to_idx={}
    for i,node_id in enumerate(sorted_ids):
        id_to_idx[node_id]=i
    
    for node in tqdm(nodes):
        current_node = node
        L = [current_node]
        M = neighbors(graph, L)
        while (len(M) > 0) & (len(L) < length_max):
            M_idx = [id_to_idx[id] for id in M]
            L_idx = [id_to_idx[id] for id in L]
            closest_node = find_best_candidate(attributes_distance, M_idx, L_idx)
            L.append(sorted_ids[closest_node])
            M = neighbors(graph, L)
        snakes[current_node] = L
    return snakes


def snakes_to_matrix(snakes, node_to_idx, max_k=None):
    """Convert a collection of snakes into a boolean tensor.

    Args:
        snakes: Dictionary mapping a link identifier to its snake list.
        node_to_idx: Mapping from node identifiers to their column index.
        max_k: Maximum snake length to consider. If ``None``, use the longest snake.

    Returns:
        A boolean array of shape ``(N, max_k, P)`` where ``N`` is the number of snakes,
        ``max_k`` the maximum length, and ``P`` the number of nodes.
    """
    links = list(snakes.keys())
    N = len(links)
    if max_k is None:
        max_k = max(len(s) for s in snakes.values())
    
    M = np.zeros((N, max_k, len(node_to_idx)), dtype=bool)
    for i, link in enumerate(links):
        snake = snakes[link][:max_k]
        for k, node in enumerate(snake):
            idx = node_to_idx[node]
            M[i, k, idx] = True
    return M

def snake_similarity(snakes, node_list, max_k=None):
    """Compute a normalized similarity matrix between snakes.

    Args:
        snakes: Dictionary mapping a link identifier to its snake list.
        node_list: Ordered list of nodes used to build the index mapping.
        max_k: Maximum snake length to consider. If ``None``, use the longest snake.

    Returns:
        A normalized similarity matrix where each entry measures shared snake positions.
    """
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}
    M = snakes_to_matrix(snakes, node_to_idx, max_k=max_k)
    N, K, _ = M.shape
    W = np.zeros((N, N), dtype=int)
    for k in tqdm(range(K)):
        slice_k = M[:, k, :]  # shape (N, num_nodes)
        inter = slice_k @ slice_k.T
        W += inter
    
    return W/W.max()