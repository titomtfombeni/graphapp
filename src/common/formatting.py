"""Pure number/string formatting helpers shared across layers."""

from typing import List, Union

import numpy as np

Number = Union[int, float]


def pad_number(num: int, digits: int) -> str:
    return str(num).zfill(digits)


def format_thousands(
    value: Union[Number, List[Number], np.ndarray], separator: str = ",", decimals: int = 0
) -> Union[str, List[str], np.ndarray]:
    """Render a number (or list/array of numbers) with a thousands separator."""
    if isinstance(value, (int, float)):
        return f"{np.round(value, decimals):,}".replace(",", separator)

    if isinstance(value, list):
        return [f"{np.round(v, decimals):,}".replace(",", separator) for v in value]

    if isinstance(value, np.ndarray):
        rows = np.round(value, decimals).tolist()
        return np.array(
            [[f"{v:,}".replace(",", separator) for v in row] for row in rows]
        )

    raise TypeError(f"Unsupported type for format_thousands: {type(value)!r}")


def parse_float(value: Union[str, List[str], np.ndarray]) -> Union[float, List[float], np.ndarray]:
    """Parse a comma/space-formatted number string (or list/array of them)."""
    try:
        if isinstance(value, np.ndarray):
            return np.char.replace(np.char.replace(value, ",", ""), " ", "").astype(float)
        if isinstance(value, list):
            return [float(v.replace(",", "").replace(" ", "")) for v in value]
        if isinstance(value, str):
            return float(value.replace(",", "").replace(" ", ""))
    except ValueError:
        raise ValueError(f'Input "{value}" must contain numbers only') from None

    raise TypeError(f"Unsupported type for parse_float: {type(value)!r}")
