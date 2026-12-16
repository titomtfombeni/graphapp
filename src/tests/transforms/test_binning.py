import numpy as np

from src.transforms.binning import assign_bins, compute_percentile_bins


def test_compute_percentile_bins_covers_full_range():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    percentiles = [25, 50, 75]
    bins = compute_percentile_bins(values, percentiles, bin_prefix="amtbins")

    assert list(bins.columns) == ["lower", "upper", "amtbins"]
    assert bins["lower"].iloc[0] < min(values)
    assert bins["upper"].iloc[-1] > max(values)
    assert list(bins["amtbins"]) == ["amtbins01", "amtbins02", "amtbins03"]


def test_assign_bins_labels_every_value():
    values = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    percentiles = [25, 50, 75]
    labels = assign_bins(values, percentiles, bin_prefix="cntbins")

    assert len(labels) == len(values)
    assert set(labels["cntbins"]).issubset({"cntbins01", "cntbins02", "cntbins03"})


def test_assign_bins_is_monotonic_with_value_order():
    values = np.array([1, 100])
    labels = assign_bins(values, percentiles=[50], bin_prefix="b")
    # the largest value should land in the last bin
    assert labels["b"].iloc[-1] >= labels["b"].iloc[0]
