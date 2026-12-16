import numpy as np

from src.transforms import stats


def test_basic_stats_match_numpy():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats.count(values) == 5
    assert stats.total(values) == 15.0
    assert stats.mean(values) == 3.0
    assert stats.median(values) == 3.0
    assert stats.maximum(values) == 5.0
    assert stats.std_dev(values) == np.std(values)


def test_mean_and_std_dev_on_empty_array():
    values = np.array([])
    assert stats.mean(values) == 0
    assert stats.std_dev(values) == 0


def test_coefficient_of_variation_zero_mean_guard():
    values = np.array([-1.0, 1.0])
    assert stats.coefficient_of_variation(values) == 0


def test_summarise_matches_individual_functions():
    values = np.array([10.0, 20.0, 30.0])
    summary = stats.summarise(values)
    assert summary["count"] == stats.count(values)
    assert summary["sum"] == stats.total(values)
    assert summary["average"] == stats.mean(values)
    assert summary["std"] == stats.std_dev(values)


def test_summarise_empty_array():
    summary = stats.summarise(np.array([]))
    assert summary == {
        "count": 0,
        "sum": 0,
        "average": 0,
        "median": 0,
        "max": 0,
        "std": 0,
        "cov": 0,
    }
