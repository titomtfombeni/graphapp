"""Time-window bucketing of raw transactions for temporal graph analysis."""

from typing import Dict

import pandas as pd

DEFAULT_WINDOW_COL = "time_window"


def assign_time_window(
    data: pd.DataFrame, date_field: str, window: str = "M", window_col: str = DEFAULT_WINDOW_COL
) -> pd.DataFrame:
    """Label each row with the time window it falls in.

    ``window`` is a pandas offset alias: "D" daily, "W" weekly, "M" monthly,
    "Q" quarterly, etc.
    """
    labelled = data.copy()
    parsed_dates = pd.to_datetime(labelled[date_field])
    labelled[window_col] = parsed_dates.dt.to_period(window).astype(str)
    return labelled


def split_into_windows(
    data: pd.DataFrame, date_field: str, window: str = "M", window_col: str = DEFAULT_WINDOW_COL
) -> Dict[str, pd.DataFrame]:
    """Split raw transactions into one DataFrame per time window, in
    chronological order (dict insertion order)."""
    labelled = assign_time_window(data, date_field, window, window_col)
    windows = {
        label: group.drop(columns=[window_col]) for label, group in labelled.groupby(window_col)
    }
    return dict(sorted(windows.items()))
