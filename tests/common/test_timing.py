import re
from datetime import datetime

from src.common.timing import describe_elapsed_time, timestamp_suffix


def test_describe_elapsed_time_seconds():
    assert "sec(s)" in describe_elapsed_time(0, 30)


def test_describe_elapsed_time_minutes():
    assert "min(s)" in describe_elapsed_time(0, 300)


def test_timestamp_suffix_format():
    suffix = timestamp_suffix(datetime(2026, 9, 16, 8, 5, 3))
    assert suffix == "_20260916_08h05m03s"
    assert re.fullmatch(r"_\d{8}_\d{2}h\d{2}m\d{2}s", suffix)
