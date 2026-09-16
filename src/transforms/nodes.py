"""Build the node (account/entity) summary table from raw transactions."""

import pandas as pd

from src.config import ModelParams
from src.transforms import stats

_STAT_FUNCTIONS = [
    stats.count,
    stats.total,
    stats.mean,
    stats.median,
    stats.maximum,
    stats.std_dev,
    stats.coefficient_of_variation,
]
_STAT_NAMES = ["count", "sum", "mean", "median", "max", "std", "cov"]


def _grouped_stats(
    raw_data: pd.DataFrame, params: ModelParams, group_col: str, suffix: str
) -> pd.DataFrame:
    grouped = raw_data.groupby(group_col)[params.calc_field].agg(_STAT_FUNCTIONS).reset_index()
    grouped.columns = [params.nodes_col] + [f"{name}_{suffix}" for name in _STAT_NAMES]
    return grouped


def build_node_table(raw_data: pd.DataFrame, params: ModelParams) -> pd.DataFrame:
    """Build the node summary table: one row per account, combining its
    activity as both a source (payer) and a target (beneficiary)."""
    src_stats = _grouped_stats(raw_data, params, params.source, "src")
    tgt_stats = _grouped_stats(raw_data, params, params.target, "tgt")

    merged = pd.merge(src_stats, tgt_stats, on=params.nodes_col, how="outer").fillna(0)

    merged["count"] = merged["count_src"] + merged["count_tgt"]
    merged["sum"] = merged["sum_src"] + merged["sum_tgt"]
    merged["ave"] = merged["sum"] / merged["count"]

    return merged.sort_values(by=params.sort_by, ascending=False).reset_index(drop=True)
