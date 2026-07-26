"""Generic preprocessing helpers for transportation representation notebooks.
"""

from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd


class RepresentationPreprocessor:
    """Reusable preprocessing utilities for representation notebooks.
    """

    @staticmethod
    def parse_traffic_string(value: str | None):
        """Parse a traffic string encoded as a list of numbers.

        Args:
            value: Raw traffic content as a string.

        Returns:
            A list of floats extracted from the raw string.
        """
        if not isinstance(value, str):
            return []

        cleaned = value.replace("[", "").replace("]", "").replace("\n", " ").replace("'", "").strip()
        parts = [item.strip() for item in cleaned.replace(",", " ").split() if item.strip()]
        return [float(item) for item in parts]

    @staticmethod
    def parse_speed(value: str | None):
        """Parse a speed string encoded with newline-separated numeric values.

        Args:
            value: Raw speed content as a string.

        Returns:
            A list of floats extracted from the raw string.
        """
        if not isinstance(value, str):
            return []

        normalized = re.sub(r"(?<=\d)\s+(?=-?\d)", ",", value)
        return list(ast.literal_eval(",".join(normalized.splitlines())))

    @staticmethod
    def minmax_normalize(values: np.ndarray | list):
        """Normalize a vector or a collection of values with min-max scaling.

        Args:
            values: Raw values to normalize.

        Returns:
            A normalized array. Constant vectors are returned as zeros.
        """
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            return arr
        min_value = float(arr.min())
        max_value = float(arr.max())
        if min_value == max_value:
            return np.zeros_like(arr, dtype=float)
        return (arr - min_value) / (max_value - min_value)

    @staticmethod
    def proportion(values: np.ndarray | list):
        """Convert a vector into proportions summing to one.

        Args:
            values: Raw values to normalize.

        Returns:
            A normalized array of proportions. Empty or constant-zero inputs
            return an empty or zero array respectively.
        """
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            return arr
        total = float(arr.sum())
        if total == 0.0:
            return np.zeros_like(arr, dtype=float)
        return arr / total

    @staticmethod
    def build_minutes_bins(step: int = 5, max_value: int = 60):
        """Create the minute bins used by the London representation notebook.

        Args:
            step: Width of each duration bin, in minutes.
            max_value: Upper bound for the generated bins.

        Returns:
            A tuple ``(bins, labels)`` ready for ``pd.cut``.
        """
        bins = list(range(0, int(np.ceil(max_value / step) * step) + step, step)) + [float("inf")]
        labels = [
            f"{bins[i]}–{bins[i + 1]}" if np.isfinite(bins[i + 1]) else f"{bins[i]}+"
            for i in range(len(bins) - 1)
        ]
        return bins, labels

    @classmethod
    def enrich_journeys(
        cls,
        data: pd.DataFrame,
        step: int = 5,
        max_value: int = 60,
    ):
        """Enrich a journeys dataframe with temporal features used by London.

        Args:
            data: Input journeys dataframe.
            step: Width of the duration bins, in minutes.
            max_value: Maximum duration bucket used to build the bins.

        Returns:
            A copy of the dataframe with derived temporal columns.
        """
        enriched = data.copy()
        enriched["Start date"] = pd.to_datetime(enriched["Start date"], format="mixed")
        enriched["End date"] = pd.to_datetime(enriched["End date"], format="mixed")
        enriched["day_of_week"] = enriched["Start date"].dt.dayofweek
        enriched["hour"] = enriched["Start date"].dt.hour
        enriched["minutes"] = enriched["Total duration (ms)"] / 60000
        bins, labels = cls.build_minutes_bins(step=step, max_value=max_value)
        enriched["minutes_classes"] = pd.cut(enriched["minutes"], bins=bins, labels=labels, right=False)
        return enriched

    @classmethod
    def resume_journeys(
        cls,
        data: pd.DataFrame,
        step: int = 5,
        max_value: int = 60,
    ):
        """Aggregate a journeys dataframe into traffic, speed and OD summaries.

        Args:
            data: Input journeys dataframe.
            step: Width of the duration bins, in minutes.
            max_value: Maximum duration bucket used to build the bins.

        Returns:
            A tuple ``(traffic, speed, od_ct)`` with aggregated summaries.
        """
        enriched = cls.enrich_journeys(data, step=step, max_value=max_value)

        od_ct = (
            enriched.groupby(["Start station number", "End station number"])
            .size()
            .reset_index(name="ct")
        )

        traffic_departures = (
            enriched.groupby(["Start station number", "day_of_week", "hour"])
            .size()
            .reset_index(name="ct")
            .rename(columns={"Start station number": "number"})
        )
        traffic_departures["type"] = "departures"

        traffic_arrivals = (
            enriched.groupby(["End station number", "day_of_week", "hour"])
            .size()
            .reset_index(name="ct")
            .rename(columns={"End station number": "number"})
        )
        traffic_arrivals["type"] = "arrivals"

        traffic = pd.concat([traffic_arrivals, traffic_departures])

        speed_departures = (
            enriched.groupby(["Start station number", "minutes_classes"], observed=True)
            .size()
            .reset_index(name="ct")
            .rename(columns={"Start station number": "number"})
        )
        speed_departures["type"] = "departures"

        speed_arrivals = (
            enriched.groupby(["End station number", "minutes_classes"], observed=True)
            .size()
            .reset_index(name="ct")
            .rename(columns={"End station number": "number"})
        )
        speed_arrivals["type"] = "arrivals"

        speed = pd.concat([speed_arrivals, speed_departures])

        return traffic, speed, od_ct

    @classmethod
    def normalize_sequence_collection(
        cls,
        sequences: list | np.ndarray,
    ):
        """Normalize a collection of sequences.

        Args:
            sequences: Iterable of sequence-like arrays.

        Returns:
            A list of normalized arrays.
        """
        return [cls.minmax_normalize(sequence) for sequence in sequences]

    @classmethod
    def normalize_lists(
        cls,
        sequences: list | np.ndarray,
    ):
        """Normalize a collection of sequence-like values.

        This helper mirrors the notebook naming used in the representation
        notebooks while delegating to the generic sequence normalization logic.

        Args:
            sequences: Iterable of sequences to normalize.

        Returns:
            A list of normalized arrays.
        """
        return cls.normalize_sequence_collection(sequences)

    @staticmethod
    def align_to_reference(
        dataframe: pd.DataFrame,
        reference_ids: list,
        id_column: str,
    ):
        """Align a dataframe to a fixed ordered list of ids.

        Args:
            dataframe: Input dataframe.
            reference_ids: Canonical order of ids.
            id_column: Name of the id column.

        Returns:
            A dataframe aligned on ``reference_ids``.
        """
        aligned = dataframe.copy()
        if id_column not in aligned.columns:
            raise KeyError(f"Missing id column: {id_column}")
        aligned = aligned.set_index(id_column)
        aligned = aligned.loc[reference_ids]
        return aligned.reset_index()

    @staticmethod
    def complete_multiindex(
        dataframe: pd.DataFrame,
        index_columns: list[str],
        full_index: pd.MultiIndex,
        fill_value: float = 0.0,
    ):
        """Reindex a dataframe on a full cartesian product.

        Args:
            dataframe: Input dataframe.
            index_columns: Columns to use as index.
            full_index: Complete MultiIndex used as target index.
            fill_value: Value used to fill missing index combinations.

        Returns:
            A dataframe indexed on the full cartesian product.
        """
        if not set(index_columns).issubset(dataframe.columns):
            raise KeyError("index_columns must exist in dataframe")
        completed = (
            dataframe.set_index(index_columns)
            .reindex(full_index, fill_value=fill_value)
            .reset_index()
        )
        return completed

    @staticmethod
    def build_distance_matrix(
        values: np.ndarray,
        distance_function,
    ):
        """Build a pairwise distance matrix from a collection of arrays.

        Args:
            values: Collection of objects to be passed to ``distance_function``.
            distance_function: Callable that returns a pairwise distance matrix.

        Returns:
            A dense numpy distance matrix.
        """
        if len(values) == 0:
            return np.zeros((0, 0))
        return np.asarray(distance_function(values), dtype=float)
