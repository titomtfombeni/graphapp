import pandas as pd

from src.config import ModelParams
from src.transforms.edges import (
    add_summary_stats,
    build_edge_table,
    get_edge_stats,
    group_values,
    pivot_edges,
)


def _raw_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "payer": ["A", "A", "A", "B", "B"],
            "beneficiary": ["X", "X", "Y", "X", "X"],
            "amount": [100, 200, 50, 10, 20],
        }
    )


def test_pivot_edges_aggregates_per_pair():
    pivot = pivot_edges(_raw_data(), "payer", "beneficiary", "amount", ["count", "sum"])
    row = pivot[(pivot["payer"] == "A") & (pivot["beneficiary"] == "X")].iloc[0]
    assert row["count"] == 2
    assert row["sum"] == 300


def test_group_values_collects_arrays_per_group():
    grouped = group_values(_raw_data(), "amount", ["payer", "beneficiary"])
    row = grouped[(grouped["payer"] == "A") & (grouped["beneficiary"] == "X")].iloc[0]
    assert sorted(row["amount"]) == [100, 200]


def test_add_summary_stats_adds_expected_columns():
    grouped = group_values(_raw_data(), "amount", ["payer", "beneficiary"])
    grouped = add_summary_stats(grouped, "amount")
    assert {"count", "sum", "mean", "median", "max", "std", "cov"}.issubset(grouped.columns)


def test_build_edge_table_end_to_end():
    params = ModelParams(
        source="payer",
        target="beneficiary",
        calc_field="amount",
        sort_by="count",
        sum_percentiles=[50],
        count_percentiles=[50],
    )
    edge_table = build_edge_table(_raw_data(), params)

    assert "amtbins" in edge_table.columns
    assert "cntbins" in edge_table.columns
    # sorted descending by count
    assert edge_table["count"].is_monotonic_decreasing
    # value-array column moved to the end
    assert edge_table.columns[-1] == "amount"


def test_get_edge_stats_looks_up_single_edge():
    params = ModelParams(source="payer", target="beneficiary", calc_field="amount", sort_by="count")
    edge_table = build_edge_table(_raw_data(), params)
    stats = get_edge_stats(edge_table, "A", "payer", "X", "beneficiary", "amount")
    assert stats["count"] == 2
    assert stats["sum"] == 300
