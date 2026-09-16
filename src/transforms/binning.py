"""Percentile-based binning used to bucket edge amounts/counts for review."""

from typing import List, Sequence

import numpy as np
import pandas as pd


def compute_percentile_bins(
    values: Sequence[float], percentiles: Sequence[float], bin_prefix: str = "databin"
) -> pd.DataFrame:
    """Build [lower, upper) bin ranges at the given percentiles of ``values``.

    The lowest bin's lower bound and the highest bin's upper bound are
    widened by 10% so every value in ``values`` falls inside a bin.
    """
    percentile_edges = np.percentile(values, percentiles)

    lo, hi, shift = min(values), max(values), 0.1
    lo_factor = 1 - shift if lo > 0 else 1 + shift
    hi_factor = 1 + shift if hi > 0 else 1 - shift

    lower_bounds: List[float] = list(percentile_edges)
    upper_bounds = lower_bounds[1:] + [hi_factor * hi]
    lower_bounds[0] = lo_factor * lo

    bin_labels = [f"{bin_prefix}{i + 1:02}" for i in range(len(lower_bounds))]

    return pd.DataFrame({"lower": lower_bounds, "upper": upper_bounds, bin_prefix: bin_labels})


def assign_bins(
    values: Sequence[float], percentiles: Sequence[float], bin_prefix: str = "databin"
) -> pd.DataFrame:
    """Assign each value in ``values`` to a percentile bin label."""
    bins = compute_percentile_bins(values, percentiles, bin_prefix)
    upper_bounds = bins["upper"].values
    bin_labels = bins[bin_prefix].values

    indices = np.digitize(values, bins=upper_bounds, right=False)
    indices = np.clip(indices, 0, len(bin_labels) - 1)

    return pd.DataFrame(bin_labels[indices], columns=[bin_prefix])
