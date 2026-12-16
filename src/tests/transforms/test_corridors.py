import numpy as np
import pandas as pd

from src.transforms.corridors import corridor_summary


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "payer_region": ["GB", "GB", "GB", "AZ", "GB"],
            "beneficiary_region": ["TR", "TR", "GB", "GB", np.nan],
            "amount": [100.0, 50.0, 10.0, 20.0, 999.0],
        }
    )


def test_corridor_summary_aggregates_count_and_total():
    summary = corridor_summary(_data(), "payer_region", "beneficiary_region", "amount")
    gb_tr = summary[(summary["source_region"] == "GB") & (summary["target_region"] == "TR")].iloc[0]

    assert gb_tr["count"] == 2
    assert gb_tr["total"] == 150.0


def test_corridor_summary_drops_rows_missing_either_region():
    summary = corridor_summary(_data(), "payer_region", "beneficiary_region", "amount")
    assert summary["total"].sum() == 180.0  # the amount=999.0 row (missing beneficiary) is excluded


def test_corridor_summary_sorted_by_total_descending():
    summary = corridor_summary(_data(), "payer_region", "beneficiary_region", "amount")
    assert summary["total"].is_monotonic_decreasing


def test_corridor_summary_handles_self_corridor():
    # GB -> GB is a legitimate corridor, not a special case.
    summary = corridor_summary(_data(), "payer_region", "beneficiary_region", "amount")
    gb_gb = summary[(summary["source_region"] == "GB") & (summary["target_region"] == "GB")]
    assert len(gb_gb) == 1
    assert gb_gb.iloc[0]["total"] == 10.0


def test_corridor_summary_empty_input():
    empty = pd.DataFrame(columns=["payer_region", "beneficiary_region", "amount"])
    summary = corridor_summary(empty, "payer_region", "beneficiary_region", "amount")
    assert summary.empty
    assert list(summary.columns) == ["source_region", "target_region", "count", "total"]
