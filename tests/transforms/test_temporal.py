import pandas as pd

from src.transforms.temporal import assign_time_window, split_into_windows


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
