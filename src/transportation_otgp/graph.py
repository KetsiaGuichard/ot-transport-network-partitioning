"""Generic graph and affinity helpers."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path


class AffinityMatrixBuilder:
    """Build a symmetric affinity matrix from a distance matrix.
    """

    @staticmethod
    def _validate_square_matrix(matrix: np.ndarray, name: str):
        """Validate that an input matrix is square and numeric."""
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"{name} must be a square 2D array")
        return matrix

    @staticmethod
    def power_transform(distance_matrix: np.ndarray, power: float = 0.5):
        """Apply a power transform to a distance matrix and renormalize it.

        This mirrors the notebook pattern ``matrix ** power`` followed by a
        max-normalization.
        """
        distance_matrix = AffinityMatrixBuilder._validate_square_matrix(
            distance_matrix, "distance_matrix"
        )
        transformed = np.power(distance_matrix, power)
        if transformed.size:
            transformed = transformed / transformed.max()
        return transformed

    @staticmethod
    def combine(
        spatial: np.ndarray,
        attributes: np.ndarray,
        alpha: float = 0.5,
    ):
        """Linearly combine a spatial matrix and an attribute matrix.

        Args:
            spatial: Structural distance matrix.
            attributes: Attribute distance matrix.
            alpha: Weight given to the spatial component.

        Returns:
            A normalized combined distance matrix.
        """
        spatial = AffinityMatrixBuilder._validate_square_matrix(spatial, "spatial")
        attributes = AffinityMatrixBuilder._validate_square_matrix(
            attributes, "attributes"
        )
        if spatial.shape != attributes.shape:
            raise ValueError("spatial and attributes must have the same shape")

        combined = alpha * spatial + (1.0 - alpha) * attributes
        if combined.size:
            combined = combined / combined.max()
        return combined

    @staticmethod
    def mask_by_graph(
        distance_matrix: np.ndarray,
        adjacency_matrix: np.ndarray,
        max_hops: int = 2,
    ):
        """Mask a distance matrix outside a graph neighborhood.

        The notebook used a graph shortest-path reachability mask before
        applying affinity conversion. This method reproduces the same logic
        with a generic adjacency matrix.
        """
        distance_matrix = AffinityMatrixBuilder._validate_square_matrix(
            distance_matrix, "distance_matrix"
        )
        adjacency_matrix = AffinityMatrixBuilder._validate_square_matrix(
            adjacency_matrix, "adjacency_matrix"
        )
        if distance_matrix.shape != adjacency_matrix.shape:
            raise ValueError("distance_matrix and adjacency_matrix must have the same shape")

        graph_distance = shortest_path(adjacency_matrix, directed=False, unweighted=True)
        mask = graph_distance <= max_hops
        masked = np.asarray(distance_matrix, dtype=float).copy()
        if masked.size:
            masked[~mask] = np.nanmax(masked)
        return masked

    @staticmethod
    def from_distance_matrix(
        distance_matrix: np.ndarray,
        sigma: float | None = None,
    ):
        """Convert a distance matrix into a Gaussian affinity matrix.

        Args:
            distance_matrix: Square distance matrix.
            sigma: Positive bandwidth. If ``None``, the median of positive
                distances is used.

        Returns:
            A normalized symmetric affinity matrix with unit diagonal.
        """
        distance_matrix = AffinityMatrixBuilder._validate_square_matrix(
            distance_matrix, "distance_matrix"
        )

        positive_entries = distance_matrix[distance_matrix > 0]
        if sigma is None:
            sigma = float(np.median(positive_entries)) if positive_entries.size else 1.0
        sigma = max(float(sigma), 1e-12)

        affinity = np.exp(-((distance_matrix**2) / (2.0 * sigma**2)))
        np.fill_diagonal(affinity, 1.0)

        if affinity.size:
            affinity = affinity / affinity.max()
        return affinity
