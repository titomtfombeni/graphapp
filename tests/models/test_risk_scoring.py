import pandas as pd
import pytest
from pydantic import ValidationError

from src.models.risk_scoring import (
    RiskWeights,
    compute_risk_scores,
    pass_through_frequency,
    percentile_rank,
)


def _centrality_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "NodeNames": ["A", "B", "C"],
            "Betweenness_Centrality": [0.0, 0.5, 1.0],
            "PageRank": [0.1, 0.2, 0.3],
        }
    )


def _node_table() -> pd.DataFrame:
    return pd.DataFrame({"account": ["A", "B", "C"], "cov": [10.0, 50.0, 90.0]})


def _pass_through_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "window": ["W1", "W1", "W1", "W2", "W2", "W2"],
            "account": ["A", "B", "C", "A", "B", "C"],
            "is_pass_through": [False, True, False, False, True, False],
        }
    )


def test_percentile_rank_orders_values_into_zero_to_one():
    ranks = percentile_rank(pd.Series([10, 30, 20]))
    assert list(ranks) == [1 / 3, 1.0, 2 / 3]


def test_percentile_rank_uniform_series_is_zero():
    assert list(percentile_rank(pd.Series([5, 5, 5]))) == [0.0, 0.0, 0.0]


def test_percentile_rank_empty_series():
    assert percentile_rank(pd.Series(dtype=float)).empty


def test_pass_through_frequency_counts_flags_per_window():
    frequency = pass_through_frequency(_pass_through_history())
    assert frequency["B"] == 1.0  # flagged in both W1 and W2
    assert frequency["A"] == 0.0
    assert frequency["C"] == 0.0


def test_pass_through_frequency_empty_history():
    assert pass_through_frequency(pd.DataFrame()).empty


def test_risk_weights_normalised_sums_to_one():
    weights = RiskWeights(betweenness=2, pagerank=2, pass_through=0, amount_dispersion=0)
    normalised = weights.normalised()
    assert normalised == {
        "betweenness": 0.5, "pagerank": 0.5, "pass_through": 0.0, "amount_dispersion": 0.0,
    }
    assert sum(normalised.values()) == 1.0


def test_risk_weights_all_zero_raises():
    weights = RiskWeights(betweenness=0, pagerank=0, pass_through=0, amount_dispersion=0)
    with pytest.raises(ValueError):
        weights.normalised()


def test_risk_weights_rejects_negative():
    with pytest.raises(ValidationError):
        RiskWeights(betweenness=-1)


def test_compute_risk_scores_all_weight_on_pass_through_matches_frequency_ranking():
    weights = RiskWeights(betweenness=0, pagerank=0, pass_through=1, amount_dispersion=0)
    scores = compute_risk_scores(
        _centrality_table(), _node_table(), _pass_through_history(), "account", weights
    ).set_index("account")

    assert scores.loc["B", "risk_score"] == 1.0
    assert scores.loc["A", "risk_score"] == 0.0
    assert scores.loc["C", "risk_score"] == 0.0


def test_compute_risk_scores_all_weight_on_betweenness_matches_centrality_ranking():
    weights = RiskWeights(betweenness=1, pagerank=0, pass_through=0, amount_dispersion=0)
    scores = compute_risk_scores(
        _centrality_table(), _node_table(), _pass_through_history(), "account", weights
    ).set_index("account")

    assert scores.loc["C", "risk_score"] > scores.loc["B", "risk_score"] > scores.loc["A", "risk_score"]


def test_compute_risk_scores_missing_cov_column_defaults_to_zero_dispersion():
    node_table_without_cov = pd.DataFrame({"account": ["A", "B", "C"]})
    scores = compute_risk_scores(
        _centrality_table(), node_table_without_cov, _pass_through_history(), "account"
    )
    assert (scores["amount_dispersion_score"] == 0.0).all()


def test_compute_risk_scores_is_sorted_descending():
    scores = compute_risk_scores(
        _centrality_table(), _node_table(), _pass_through_history(), "account"
    )
    assert scores["risk_score"].is_monotonic_decreasing
