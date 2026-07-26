"""Generic partition evaluation utilities."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import silhouette_score


class PartitionEvaluator:
    """Evaluate a partition with graph- and attribute-based metrics.
    """

    def __init__(self, labels: np.ndarray, ids: np.ndarray | None = None):
        """Initialize the evaluator.

        Args:
            labels: Predicted cluster labels.
            ids: Optional node ids aligned with the labels.
        """
        self.labels = labels
        self.ids = None if ids is None else np.asarray(ids)

    def _partition(self, use_ids: bool = True):
        """Build the partition from labels.

        Args:
            use_ids: If ``True`` and ids are available, return the partition in
                terms of ids; otherwise use positional indexes.

        Returns:
            A list of clusters.
        """
        partition = defaultdict(set)
        for idx, label in enumerate(self.labels):
            key = self.ids[idx] if use_ids and self.ids is not None else idx
            partition[label].add(key)
        return list(map(set, partition.values()))

    def modularity(self, graph: nx.Graph, weight: str = "weight"):
        """Compute the graph modularity of the current partition.

        Args:
            graph: Graph object on which the partition is evaluated.
            weight: Edge attribute used for the modularity computation.

        Returns:
            The modularity score.
        """
        partition = self._partition(use_ids=True)
        return nx.community.modularity(graph, partition, weight=weight)

    def silhouette(self, attributes_matrix: np.ndarray):
        """Compute the silhouette score on a precomputed distance matrix.

        Args:
            attributes_matrix: Attribute-based distance matrix.

        Returns:
            The silhouette score.
        """
        return float(
            silhouette_score(attributes_matrix, self.labels, metric="precomputed")
        )

    def connectivity(self, adjacency_matrix: np.ndarray):
        """Compute a global connectivity score.

        Args:
            adjacency_matrix: Adjacency matrix of the graph.

        Returns:
            A score in ``[0, 1]`` reflecting how connected the partition is.
        """
        partition = self._partition(use_ids=False)
        n_clusters = len(partition)
        global_score = 0.0

        for cluster in partition:
            nodes = np.array(list(cluster), dtype=int)
            sub_matrix = adjacency_matrix[np.ix_(nodes, nodes)]
            _, comp_labels = connected_components(
                csgraph=sub_matrix,
                directed=False,
                connection="weak",
            )
            sizes = np.bincount(comp_labels)
            largest_component = sizes.max()
            total_size = len(nodes)
            cluster_score = largest_component / total_size
            global_score += (total_size / n_clusters) * cluster_score

        return float(global_score)

    def normalized_total_variance(self, attributes_matrix: np.ndarray):
        """Compute a normalized total within-cluster variance.

        Args:
            attributes_matrix: Attribute matrix used to define the variance.

        Returns:
            A normalized variance score.
        """
        partition = self._partition(use_ids=False)
        attributes_matrix = np.asarray(attributes_matrix)
        n = len(attributes_matrix)
        global_variance = float(np.var(attributes_matrix))

        if global_variance == 0.0:
            return 0.0

        weighted_sum = 0.0
        for cluster in partition:
            idx = np.array(list(cluster), dtype=int)
            cluster_values = attributes_matrix[idx]
            cluster_size = len(idx)
            cluster_variance = (
                float(np.var(cluster_values)) if cluster_size > 0 else 0.0
            )
            weighted_sum += cluster_size * cluster_variance

        return float(weighted_sum / (n * global_variance))

    def evaluate(
        self,
        adjacency_matrix: np.ndarray | None = None,
        attributes_matrix: np.ndarray | None = None,
        graph: nx.Graph | None = None,
):
        """Compute the main evaluation metrics for the current partition.

        Args:
            adjacency_matrix: Optional adjacency matrix used for connectivity.
            attributes_matrix: Optional attribute matrix used for TV and
                silhouette.
            graph: Optional graph used for modularity.

        Returns:
            A dictionary containing the metrics available from the passed data.
        """
        metrics: dict[str, float | int] = {"k": int(len(set(self.labels)))}

        if adjacency_matrix is not None:
            metrics["connectivity"] = self.connectivity(adjacency_matrix)
        if attributes_matrix is not None:
            metrics["TV"] = self.normalized_total_variance(attributes_matrix)
        if graph is not None and self.ids is not None:
            metrics["modularity"] = self.modularity(graph)
        if graph is not None and attributes_matrix is not None:
            metrics["silhouette"] = self.silhouette(attributes_matrix)

        return metrics
