"""Drill-down helpers: top-N rows for a field value, and its top-M neighbours."""

from typing import Any

import pandas as pd


def top_n_for_value(
    data: pd.DataFrame, field: str, value: Any, rank_field: str, top_n: int = 5
) -> pd.DataFrame:
    """The ``top_n`` rows where ``field == value``, ranked by ``rank_field``."""
    return data[data[field] == value].nlargest(top_n, rank_field)


def top_n_by_m_neighbours(
    data: pd.DataFrame,
    source_field: str,
    source_value: Any,
    rank_field: str,
    target_field: str,
    top_n: int = 5,
    top_m: int = 5,
) -> pd.DataFrame:
    """Top-N counterparties of ``source_value``, each expanded to their own top-M."""
    top_n_table = top_n_for_value(data, source_field, source_value, rank_field, top_n)

    result = pd.DataFrame()
    for counterparty in top_n_table[target_field].values:
        result = pd.concat(
            [result, top_n_for_value(data, target_field, counterparty, rank_field, top_m)],
            axis=0,
        )
    return result
