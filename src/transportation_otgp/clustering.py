"""Reusable clustering workflows for graph partitioning."""

from __future__ import annotations

from collections.abc import Mapping

import networkx as nx
import numpy as np
from sklearn.cluster import SpectralClustering as SklearnSpectralClustering

from otgp.clustering.gw_clustering import SemiRelaxedFGWClustering
from otgp.clustering.init_strategies import ClusteringInit
from otgp.clustering.utils import transport_plan_to_labels


class FGWClustering:
    """Generic semi-relaxed FGW clustering workflow.
    """

    def __init__(self, seed: int | None = None):
        """Initialize the clustering workflow.

        Args:
            seed: Optional random seed used to stabilize repeated restarts.
        """
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def compute(
        self,
        distance_structure: np.ndarray,
        distance_attributes: np.ndarray,
        attributes_matrices: Mapping[str, np.ndarray],
        k: int,
        alpha: float,
        weights: Mapping[str, float],
        powers: Mapping[str, float],
        iterations: int = 100,
):
        """Compute the best FGW clustering labels for the provided inputs.

        Args:
            distance_structure: Structural distance matrix.
            distance_attributes: Attribute distance matrix used for the
                initialization stage.
            attributes_matrices: Mapping between attribute names and matrices.
            k: Number of clusters.
            alpha: Balance between structure and attributes.
            weights: Weight for each attribute matrix.
            powers: Power applied per attribute matrix.
            iterations: Number of restarts used to select the best solution.

        Returns:
            A tuple ``(labels, score)`` with the best labels and the
            corresponding FGW loss.
        """
        rng = np.random.default_rng(self.seed)
        n = distance_attributes.shape[0]
        min_criteria = float("inf")
        best_labels: np.ndarray = np.array([])

        for _ in range(iterations):
            seed_value = int(self._rng.integers(1_000_000))

            _, ot_init = ClusteringInit(
                n=n,
                k=k,
                distance_matrix=distance_structure,
            ).embedded_kmeanspp_init(random_state=rng.integers(1_000_000))
            _, ot_attributes_init = ClusteringInit(
                n=n,
                k=k,
                distance_matrix=distance_attributes,
            ).embedded_kmeanspp_init(random_state=rng.integers(1_000_000))

            srfgw = SemiRelaxedFGWClustering(
                n=n,
                k=k,
                g0=ot_init,
                g0_attributes=ot_attributes_init,
                value=np.mean(distance_structure)
            )
            srfgw.define_method(
                weights,
                powers,
                tasks_distances={},
                tasks_barycenters={},
                alpha=alpha,
            )
            clustering = srfgw.iterate(
                distance_structure,
                attributes_matrices,
                medoid=True,
            )
            score = float(clustering["srfgw_dist"])
            if score < min_criteria:
                min_criteria = score
                best_labels = transport_plan_to_labels(clustering["ot"][-1])

        return best_labels


class LouvainClustering:
    """Compute Louvain partition labels on a weighted graph."""

    def __init__(self, seed: int | None = None):
        """Initialize the Louvain workflow.

        Args:
            seed: Optional random seed for reproducible community detection.
        """
        self.seed = seed

    def compute(
        self,
        graph: nx.Graph,
        resolution: float = 1.0,
        weight: str = "weight",
        node_order: list | None = None,
        iterations: int = 1,
    ):
        """Compute Louvain labels aligned with a requested node order.

        Args:
            graph: Weighted graph.
            resolution: Louvain resolution parameter.
            weight: Edge attribute used as the affinity weight.
            node_order: Optional ordering of nodes in the returned labels.
            iterations: Optional number of repeated runs retained for the
                best-choice interface. The public behavior is deterministic for
                ``iterations=1`` and otherwise keeps the highest-modularity
                solution for the same resolution.

        Returns:
            A numpy array of labels.
        """
        if node_order is None:
            node_order = list(graph.nodes())

        best_communities = None
        best_modularity = float("-inf")
        for _ in range(max(iterations, 1)):
            communities = nx.community.louvain_communities(
                graph,
                resolution=resolution,
                weight=weight,
                seed=self.seed,
            )
            modularity = nx.community.modularity(graph, communities, weight=weight)
            if modularity > best_modularity:
                best_modularity = modularity
                best_communities = communities

        if best_communities is None:
            raise ValueError("Louvain clustering did not produce any communities")

        node_to_label = {
            node: label
            for label, community in enumerate(best_communities)
            for node in community
        }
        return np.array([node_to_label[node] for node in node_order], dtype=int)



class SpectralClustering:
    """Generic spectral clustering wrapper for precomputed affinity matrices."""

    def __init__(self, seed: int | None = None):
        """Initialize the spectral clustering workflow.

        Args:
            seed: Optional random seed used by sklearn.
        """
        self.seed = seed

    def compute(
        self,
        affinity_matrix: np.ndarray,
        n_clusters: int,
        assign_labels: str = "kmeans",
        n_init: int = 100,
        node_order: list | None = None,
    ):
        """Compute spectral clusters from a precomputed affinity matrix.

        Args:
            affinity_matrix: Symmetric affinity matrix.
            n_clusters: Number of clusters.
            assign_labels: Label assignment strategy passed to sklearn.
            n_init: Number of k-means initializations.
            node_order: Optional ordering of nodes for the returned labels.

        Returns:
            A numpy array of labels aligned with ``node_order`` if provided.
        """
        affinity_matrix = np.asarray(affinity_matrix, dtype=float)
        if affinity_matrix.ndim != 2 or affinity_matrix.shape[0] != affinity_matrix.shape[1]:
            raise ValueError("affinity_matrix must be a square 2D array")

        spectral = SklearnSpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            assign_labels=assign_labels,
            random_state=self.seed,
            n_init=n_init,
        )
        labels = spectral.fit_predict(affinity_matrix)
        if node_order is None:
            return np.asarray(labels, dtype=int)
        if len(node_order) != len(labels):
            raise ValueError("node_order must have the same length as the affinity matrix")
        return np.asarray(labels, dtype=int)

