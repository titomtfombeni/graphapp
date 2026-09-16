"""Pure descriptive-statistics helpers used to summarise transaction amounts."""

from typing import TypedDict

import numpy as np


def count(values: np.ndarray) -> int:
    return len(values)


def total(values: np.ndarray) -> float:
    return sum(values)


def mean(values: np.ndarray) -> float:
    return sum(values) / len(values) if len(values) > 0 else 0


def median(values: np.ndarray) -> float:
    return np.median(values)


def maximum(values: np.ndarray) -> float:
    return np.max(values)


def std_dev(values: np.ndarray) -> float:
    """Population standard deviation."""
    avg = mean(values)
    return (sum((values - avg) ** 2) / len(values)) ** 0.5 if len(values) > 0 else 0


def coefficient_of_variation(values: np.ndarray) -> float:
    """Std dev as a percentage of the mean; 0 when the mean is 0."""
    avg = mean(values)
    return 100 * std_dev(values) / avg if avg != 0 else 0


class SummaryStats(TypedDict):
    count: int
    sum: float
    average: float
    median: float
    max: float
    std: float
    cov: float


def summarise(values: np.ndarray) -> SummaryStats:
    """Compute all summary statistics for a single vector in one pass."""
    if len(values) == 0:
        return SummaryStats(count=0, sum=0, average=0, median=0, max=0, std=0, cov=0)

    data_sum = np.sum(values)
    average = data_sum / len(values)
    std_deviation = np.std(values)
    cov = 100 * std_deviation / average if average != 0 else 0

    return SummaryStats(
        count=len(values),
        sum=data_sum,
        average=average,
        median=np.median(values),
        max=np.max(values),
        std=std_deviation,
        cov=cov,
    )
