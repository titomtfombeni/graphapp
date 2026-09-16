"""Aggregate transaction flows by (source region, target region) corridor.

"Region" is deliberately generic - it defaults to jurisdiction in this
dataset, but the same aggregation works for bank country or any other
categorical pair of source/target attributes.
"""

import pandas as pd


def corridor_summary(
    data: pd.DataFrame, source_region: str, target_region: str, calc_field: str
) -> pd.DataFrame:
    """One row per (source_region, target_region) corridor: transaction
    count and total amount, sorted by total descending.

    Rows missing either region are dropped - a corridor can't be plotted
    without both endpoints.
    """
    valid = data.dropna(subset=[source_region, target_region])
    grouped = (
        valid.groupby([source_region, target_region])[calc_field]
        .agg(count="count", total="sum")
        .reset_index()
        .rename(columns={source_region: "source_region", target_region: "target_region"})
    )
    return grouped.sort_values("total", ascending=False).reset_index(drop=True)
