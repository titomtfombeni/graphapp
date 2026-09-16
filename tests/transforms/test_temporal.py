import pandas as pd

from src.transforms.temporal import account_activity_span, assign_time_window, split_into_windows


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2023-01-05", "2023-01-20", "2023-02-01", "2023-02-15"],
            "payer": ["A", "B", "C", "D"],
        }
    )


def test_assign_time_window_monthly():
    labelled = assign_time_window(_data(), "date", window="M")
    assert list(labelled["time_window"]) == ["2023-01", "2023-01", "2023-02", "2023-02"]


def test_split_into_windows_groups_and_sorts_chronologically():
    windows = split_into_windows(_data(), "date", window="M")
    assert list(windows.keys()) == ["2023-01", "2023-02"]
    assert len(windows["2023-01"]) == 2
    assert len(windows["2023-02"]) == 2
    assert "time_window" not in windows["2023-01"].columns


def test_split_into_windows_daily():
    windows = split_into_windows(_data(), "date", window="D")
    assert len(windows) == 4


def _activity_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "payer": ["A", "A", "A", "B"],
            "beneficiary": ["X", "X", "Y", "X"],
            "date": ["2023-01-01", "2023-01-02", "2023-06-01", "2023-01-01"],
        }
    )


def test_account_activity_span_combines_source_and_target_roles():
    activity = account_activity_span(
        _activity_data(), "payer", "beneficiary", "date"
    ).set_index("account")

    # A: transacts 2023-01-01 to 2023-06-01 as payer -> 151 days apart, 3 txns.
    assert activity.loc["A", "transaction_count"] == 3
    assert activity.loc["A", "lifespan_days"] == 151
    assert activity.loc["A", "first_seen"] == pd.Timestamp("2023-01-01")
    assert activity.loc["A", "last_seen"] == pd.Timestamp("2023-06-01")


def test_account_activity_span_single_day_gives_zero_lifespan_and_density_equals_count():
    activity = account_activity_span(
        _activity_data(), "payer", "beneficiary", "date"
    ).set_index("account")
    # B only appears once, on a single day.
    assert activity.loc["B", "lifespan_days"] == 0
    assert activity.loc["B", "burst_density"] == 1.0


def test_account_activity_span_burst_density_favours_concentrated_activity():
    activity = account_activity_span(
        _activity_data(), "payer", "beneficiary", "date"
    ).set_index("account")
    # X receives on 2023-01-01 (from A and B) and 2023-01-02 (from A): 3 txns over 1 day span.
    assert activity.loc["X", "transaction_count"] == 3
    assert activity.loc["X", "lifespan_days"] == 1
    assert activity.loc["X", "burst_density"] == 1.5  # 3 / (1 + 1)
    # A's own activity is spread over 151 days despite the same transaction count.
    assert activity.loc["X", "burst_density"] > activity.loc["A", "burst_density"]
