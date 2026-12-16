import pandas as pd
import pytest
from pydantic import ValidationError

from src.models.risk_scoring import (
    AccountLifespanSignal,
    AmountDispersionSignal,
    BetweennessSignal,
    FanOutSignal,
    PageRankSignal,
    PassThroughSignal,
    RiskContext,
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


def _raw_data() -> pd.DataFrame:
    # A pays 3 distinct counterparties spread over 5 months (high fan-out,
    # low burst); B pays only X, same day X also receives from A (X: no
    # fan-out at all, but a burst - 2 transactions on a single day).
    return pd.DataFrame(
        {
            "payer": ["A", "A", "A", "B"],
            "beneficiary": ["X", "Y", "Z", "X"],
            "date": ["2023-01-01", "2023-01-02", "2023-06-01", "2023-01-01"],
        }
    )


def _context(**overrides) -> RiskContext:
    defaults = dict(
        centrality_table=_centrality_table(),
        node_table=_node_table(),
        pass_through_history=_pass_through_history(),
        nodes_col="account",
        source="payer",
        target="beneficiary",
        raw_data=_raw_data(),
        date_field="date",
    )
    defaults.update(overrides)
    return RiskContext(**defaults)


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


def test_risk_weights_defaults_to_one_for_unspecified_signals():
    weights = RiskWeights()
    assert weights.weight_for("betweenness") == 1.0
    assert weights.weight_for("anything_unregistered") == 1.0


def test_risk_weights_rejects_negative():
    with pytest.raises(ValidationError):
        RiskWeights(weights={"betweenness": -1})


def test_individual_signals_compute_expected_scores():
    context = _context()
    assert list(BetweennessSignal().compute(context)) == [1 / 3, 2 / 3, 1.0]
    assert list(PageRankSignal().compute(context)) == [1 / 3, 2 / 3, 1.0]
    assert list(AmountDispersionSignal().compute(context)) == [1 / 3, 2 / 3, 1.0]
    assert PassThroughSignal().compute(context)["B"] == 1.0


def test_fan_out_signal_ranks_by_distinct_counterparties():
    context = _context()
    fan_out = FanOutSignal().compute(context)
    # A pays 3 distinct counterparties, B pays 1 -> A ranks higher.
    assert fan_out["A"] > fan_out["B"]


def test_fan_out_signal_without_raw_data_is_empty():
    context = _context(raw_data=None)
    assert FanOutSignal().compute(context).empty


def test_amount_dispersion_signal_missing_cov_column():
    context = _context(node_table=pd.DataFrame({"account": ["A", "B", "C"]}))
    assert AmountDispersionSignal().compute(context).empty


def test_account_lifespan_signal_ranks_concentrated_activity_higher():
    context = _context()
    lifespan = AccountLifespanSignal().compute(context)
    # X's 2 transactions land on the same day; A's 3 span 5 months.
    assert lifespan["X"] > lifespan["A"]


def test_account_lifespan_signal_without_raw_data_is_empty():
    context = _context(raw_data=None)
    assert AccountLifespanSignal().compute(context).empty


def test_account_lifespan_signal_without_date_field_is_empty():
    context = _context(date_field=None)
    assert AccountLifespanSignal().compute(context).empty


def test_compute_risk_scores_default_signals_produce_expected_columns():
    scores = compute_risk_scores(_context())
    expected_columns = {
        "account", "betweenness_score", "pagerank_score", "pass_through_score",
        "amount_dispersion_score", "fan_out_score", "lifespan_burst_score", "risk_score",
    }
    assert set(scores.columns) == expected_columns
    assert scores["risk_score"].is_monotonic_decreasing


def test_compute_risk_scores_all_weight_on_pass_through_matches_frequency_ranking():
    weights = RiskWeights(weights={"pass_through": 1.0})
    signals = [PassThroughSignal()]
    scores = compute_risk_scores(_context(), signals=signals, weights=weights).set_index("account")

    assert scores.loc["B", "risk_score"] == 1.0
    assert scores.loc["A", "risk_score"] == 0.0
    assert scores.loc["C", "risk_score"] == 0.0


def test_compute_risk_scores_requires_at_least_one_signal():
    with pytest.raises(ValueError):
        compute_risk_scores(_context(), signals=[])


def test_compute_risk_scores_requires_positive_total_weight():
    weights = RiskWeights(weights={"betweenness": 0})
    with pytest.raises(ValueError):
        compute_risk_scores(_context(), signals=[BetweennessSignal()], weights=weights)


def test_compute_risk_scores_with_a_custom_registered_signal():
    """Extensibility check: a brand-new signal, defined entirely outside
    src/models/risk_scoring.py, plugs in without touching compute_risk_scores."""

    class AlwaysMaximalForB:
        name = "custom_flag"

        def compute(self, context: RiskContext) -> pd.Series:
            return pd.Series({"A": 0.0, "B": 1.0, "C": 0.0})

    scores = compute_risk_scores(
        _context(),
        signals=[BetweennessSignal(), AlwaysMaximalForB()],
        weights=RiskWeights(weights={"betweenness": 0, "custom_flag": 1}),
    ).set_index("account")

    assert "custom_flag_score" in scores.columns
    assert scores.loc["B", "risk_score"] == 1.0
    assert scores.loc["A", "risk_score"] == 0.0
