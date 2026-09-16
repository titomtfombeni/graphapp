"""Composite account risk score combining pluggable signals into one
transparent, explainable number.

This is a rank-based heuristic, not a trained model: every input signal is
percentile-ranked to [0, 1] before combining, so a single heavy-tailed value
(one huge transaction, one unusually high-degree hub) can't dominate the
score, and every score decomposes back into its component parts - a
compliance reviewer can see *why* an account was surfaced, not just a number.

New signals are added by implementing ``RiskSignal`` and registering an
instance in ``DEFAULT_SIGNALS`` (or passing a custom list to
``compute_risk_scores``) - the aggregation, weighting and normalisation logic
never needs to change.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Sequence

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.transforms.temporal import account_activity_span


@dataclass
class RiskContext:
    """Everything a ``RiskSignal`` might need. Signals pull only what they
    use - adding a new input here never breaks existing signals."""

    centrality_table: pd.DataFrame
    node_table: pd.DataFrame
    pass_through_history: pd.DataFrame
    nodes_col: str
    source: str
    target: str
    raw_data: Optional[pd.DataFrame] = None
    date_field: Optional[str] = None


class RiskSignal(Protocol):
    """A single named risk factor: a score per account, indexed by account name.

    Most signals should rank-normalise internally (see ``percentile_rank``)
    before returning, so the raw scale stays meaningful on its own (e.g.
    "flagged 3 of 5 windows" is more legible than a bare relative rank) -
    ``compute_risk_scores`` combines whatever scale each signal returns.
    """

    name: str

    def compute(self, context: RiskContext) -> pd.Series: ...


def percentile_rank(series: pd.Series) -> pd.Series:
    """Rank-normalise to (0, 1]; robust to the heavy-tailed amounts typical
    of transaction data, unlike min-max scaling."""
    if series.empty or series.nunique() <= 1:
        return pd.Series(0.0, index=series.index)
    return series.rank(pct=True)


def pass_through_frequency(pass_through_history: pd.DataFrame) -> pd.Series:
    """Fraction of observed time windows in which each account was flagged
    as a pass-through (inflow ~= outflow within the window)."""
    if pass_through_history.empty:
        return pd.Series(dtype=float)
    window_count = pass_through_history["window"].nunique()
    flagged = pass_through_history.groupby("account")["is_pass_through"].sum()
    return flagged / window_count


class BetweennessSignal:
    """How often an account sits on the shortest path between others -
    a classic layering/intermediary signal."""

    name = "betweenness"

    def compute(self, context: RiskContext) -> pd.Series:
        series = context.centrality_table.set_index("NodeNames")["Betweenness_Centrality"]
        return percentile_rank(series)


class PageRankSignal:
    """Overall importance/influence in the flow network."""

    name = "pagerank"

    def compute(self, context: RiskContext) -> pd.Series:
        series = context.centrality_table.set_index("NodeNames")["PageRank"]
        return percentile_rank(series)


class AmountDispersionSignal:
    """Coefficient of variation of an account's own transaction amounts -
    irregular transaction sizing."""

    name = "amount_dispersion"

    def compute(self, context: RiskContext) -> pd.Series:
        if "cov" not in context.node_table.columns:
            return pd.Series(dtype=float)
        series = context.node_table.set_index(context.nodes_col)["cov"]
        return percentile_rank(series)


class PassThroughSignal:
    """Fraction of time windows an account's inflow ~= outflow - see
    ``src.graphs.temporal.pass_through_history``. Already bounded to [0, 1]
    by construction, so it is *not* rank-normalised further: "flagged in
    half of observed windows" is more legible than a relative rank."""

    name = "pass_through"

    def compute(self, context: RiskContext) -> pd.Series:
        return pass_through_frequency(context.pass_through_history)


class FanOutSignal:
    """Distinct counterparties an account paid, as the *source* of funds -
    a "distributor" shell sending to hundreds of one-off beneficiaries looks
    very different from an account with a few repeat counterparties, even at
    the same transaction count. Requires ``context.raw_data``."""

    name = "fan_out"

    def compute(self, context: RiskContext) -> pd.Series:
        if context.raw_data is None:
            return pd.Series(dtype=float)
        distinct_counterparties = context.raw_data.groupby(context.source)[context.target].nunique()
        return percentile_rank(distinct_counterparties)


class AccountLifespanSignal:
    """Transactions concentrated into a short active window rather than
    spread across the whole observation period - a "used heavily then
    abandoned" shell-company account looks very different from one with the
    same transaction count spread over years, even though a simple count
    would treat them identically. Requires ``context.raw_data`` and
    ``context.date_field``."""

    name = "lifespan_burst"

    def compute(self, context: RiskContext) -> pd.Series:
        if context.raw_data is None or context.date_field is None:
            return pd.Series(dtype=float)
        activity = account_activity_span(
            context.raw_data, context.source, context.target, context.date_field
        )
        density = activity.set_index("account")["burst_density"]
        return percentile_rank(density)


DEFAULT_SIGNALS: Sequence[RiskSignal] = (
    BetweennessSignal(),
    PageRankSignal(),
    PassThroughSignal(),
    AmountDispersionSignal(),
    FanOutSignal(),
    AccountLifespanSignal(),
)


class RiskWeights(BaseModel):
    """Relative importance of each signal, by name. A signal not given an
    explicit weight defaults to 1.0. Renormalised to sum to 1 over exactly
    the signals being combined for a given scoring run - so registering a
    new signal never requires touching this model."""

    weights: Dict[str, float] = Field(default_factory=dict)

    @field_validator("weights")
    @classmethod
    def _no_negative_weights(cls, value: Dict[str, float]) -> Dict[str, float]:
        for name, weight in value.items():
            if weight < 0:
                raise ValueError(f"Weight for signal '{name}' must be >= 0, got {weight}")
        return value

    def weight_for(self, signal_name: str) -> float:
        return self.weights.get(signal_name, 1.0)


def compute_risk_scores(
    context: RiskContext,
    signals: Optional[Sequence[RiskSignal]] = None,
    weights: Optional[RiskWeights] = None,
) -> pd.DataFrame:
    """One row per account: its composite risk score and each signal's
    contribution (as ``<signal.name>_score`` columns).

    ``context.centrality_table`` must include the extended metrics - see
    ``src.graphs.centrality.centrality_table(graph, extended=True)``.
    """
    signals = list(signals) if signals is not None else list(DEFAULT_SIGNALS)
    if not signals:
        raise ValueError("At least one risk signal is required")
    weights = weights or RiskWeights()

    scores = context.centrality_table[["NodeNames"]].rename(columns={"NodeNames": "account"})

    signal_columns = {}
    for signal in signals:
        raw_scores = signal.compute(context)
        column = f"{signal.name}_score"
        scores[column] = scores["account"].map(raw_scores).fillna(0.0)
        signal_columns[signal.name] = column

    signal_weights = {signal.name: weights.weight_for(signal.name) for signal in signals}
    total_weight = sum(signal_weights.values())
    if total_weight <= 0:
        raise ValueError("At least one signal weight must be positive")

    scores["risk_score"] = sum(
        (signal_weights[signal.name] / total_weight) * scores[signal_columns[signal.name]]
        for signal in signals
    )

    return scores.sort_values("risk_score", ascending=False).reset_index(drop=True)
