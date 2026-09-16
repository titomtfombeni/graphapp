import numpy as np
import pytest

from src.common.formatting import format_thousands, pad_number, parse_float


def test_pad_number():
    assert pad_number(7, 3) == "007"


def test_format_thousands_scalar():
    assert format_thousands(1234567) == "1,234,567"


def test_format_thousands_custom_separator_and_decimals():
    assert format_thousands(1234.5678, separator=" ", decimals=2) == "1 234.57"


def test_format_thousands_list():
    assert format_thousands([1000, 2000]) == ["1,000", "2,000"]


def test_format_thousands_rejects_unsupported_type():
    with pytest.raises(TypeError):
        format_thousands({"a": 1})


def test_parse_float_scalar_and_list():
    assert parse_float("1,234.5") == 1234.5
    assert parse_float(["1,000", "2 000"]) == [1000.0, 2000.0]


def test_parse_float_array():
    result = parse_float(np.array(["1,000", "2,000"]))
    assert list(result) == [1000.0, 2000.0]


def test_parse_float_invalid_string_raises():
    with pytest.raises(ValueError):
        parse_float("not-a-number")
