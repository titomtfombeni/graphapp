"""Elapsed-time reporting and timestamp helpers."""

from datetime import datetime

_TIME_UNITS = [
    (60, "sec(s)"),
    (60 * 60, "min(s)"),
    (60 * 60 * 60, "hr(s)"),
    (60 * 60 * 60 * 24, "day(s)"),
]


def describe_elapsed_time(start_time: float, end_time: float, decimals: int = 4) -> str:
    """Human-readable elapsed time between two ``time.time()``-style timestamps."""
    elapsed = end_time - start_time

    for unit_seconds, unit_label in _TIME_UNITS:
        if elapsed < unit_seconds:
            scaled = round(elapsed / max(unit_seconds / 60, 1), decimals)
            return f"Est. run time {scaled} {unit_label}"

    days = round(elapsed / (60 * 60 * 24), decimals)
    return f"Est. run time {days} day(s)"


def timestamp_suffix(now: datetime | None = None) -> str:
    """A filename-safe ``_YYYYMMDD_HHhMMmSSs`` timestamp suffix."""
    now = now or datetime.now()
    return f"_{now.year}{now.month:02}{now.day:02}_{now.hour:02}h{now.minute:02}m{now.second:02}s"
