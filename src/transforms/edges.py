"""Build and query the edge (payer -> beneficiary) summary table."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import ModelParams
from src.transforms import stats
from src.transforms.binning import assign_bins


def pivot_edges(
    data: pd.DataFrame, source: str, target: str, calc_field: str, agg_list: List[str]
) -> pd.DataFrame:
    """Aggregate ``calc_field`` for every (source, target) pair."""
    return data.groupby([source, target])[calc_field].agg(agg_list).reset_index().fillna(0)


def group_values(data: pd.DataFrame, calc_field: str, group_by: List[str]) -> pd.DataFrame:
    """Group rows and collect ``calc_field`` values per group into an array."""
    return data.groupby(group_by)[calc_field].apply(np.array).reset_index()


def add_summary_stats(grouped: pd.DataFrame, calc_field: str) -> pd.DataFrame:
    """Expand a column of value-arrays into count/sum/mean/median/max/std/cov columns."""
    grouped["count"] = grouped[calc_field].apply(stats.count)
    grouped["sum"] = grouped[calc_field].apply(stats.total)
    grouped["mean"] = grouped[calc_field].apply(stats.mean)
    grouped["median"] = grouped[calc_field].apply(stats.median)
    grouped["max"] = grouped[calc_field].apply(stats.maximum)
    grouped["std"] = grouped[calc_field].apply(stats.std_dev)
    grouped["cov"] = grouped[calc_field].apply(stats.coefficient_of_variation)
    return grouped


def build_edge_table(raw_data: pd.DataFrame, params: ModelParams) -> pd.DataFrame:
    """Build the edge summary table: one row per (source, target) pair."""
    grouped = group_values(raw_data, params.calc_field, [params.source, params.target])
    grouped = add_summary_stats(grouped, params.calc_field)

    grouped["amtbins"] = assign_bins(
        grouped["sum"], params.sum_percentiles, bin_prefix="amtbins"
    )["amtbins"]
    grouped["cntbins"] = assign_bins(
        grouped["count"], params.count_percentiles, bin_prefix="cntbins"
    )["cntbins"]

    grouped = grouped.sort_values(by=params.sort_by, ascending=False).reset_index(drop=True)

    # Move the raw value-array column to the end for readability.
    value_arrays = grouped.pop(params.calc_field)
    grouped[params.calc_field] = value_arrays

    return grouped


def get_edge_stats(
    edge_table: pd.DataFrame, source_value: Any, source_field: str,
    target_value: Any, target_field: str, calc_field: str,
) -> Dict[str, Any]:
    """Look up the summary stats for a single (source, target) edge."""
    edge = edge_table[
        (edge_table[source_field] == source_value) & (edge_table[target_field] == target_value)
    ]
    stats_only = edge.loc[:, ~edge.columns.str.startswith(calc_field)]
    return stats_only.to_dict("records")[0]
