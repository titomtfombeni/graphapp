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


def account_activity_span(
    data: pd.DataFrame, source: str, target: str, date_field: str
) -> pd.DataFrame:
    """First/last activity date, transaction count, and burst density
    (transactions per active day) for every account - combining its
    activity as both source and target.

    ``burst_density`` is high for accounts whose transactions cluster into
    a short window (many transactions, few active days) rather than
    spreading evenly across the whole observation period - a "used
    heavily then abandoned" shell-company pattern reads very differently
    from an account with the same transaction count spread over years.
    """
    dates = pd.to_datetime(data[date_field])
    source_rows = pd.DataFrame({"account": data[source], "date": dates})
    target_rows = pd.DataFrame({"account": data[target], "date": dates})
    combined = pd.concat([source_rows, target_rows], ignore_index=True)

    activity = combined.groupby("account")["date"].agg(
        first_seen="min", last_seen="max", transaction_count="count"
    )
    activity["lifespan_days"] = (activity["last_seen"] - activity["first_seen"]).dt.days
    activity["burst_density"] = activity["transaction_count"] / (activity["lifespan_days"] + 1)

    return activity.reset_index()
