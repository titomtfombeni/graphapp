"""Composite account risk score combining centrality, temporal, and amount-
dispersion signals into one transparent, explainable number.

This is a rank-based heuristic, not a trained model: every input signal is
percentile-ranked to [0, 1] before combining, so a single heavy-tailed value
(one huge transaction, one unusually high-degree hub) can't dominate the
score, and every score decomposes back into its component parts - a
compliance reviewer can see *why* an account was surfaced, not just a number.
"""

from typing import Dict, Optional

import pandas as pd
from pydantic import BaseModel, Field


class RiskWeights(BaseModel):
    """Relative importance of each signal; renormalised to sum to 1."""

    betweenness: float = Field(1.0, ge=0)
    pagerank: float = Field(1.0, ge=0)
    pass_through: float = Field(1.0, ge=0)
    amount_dispersion: float = Field(1.0, ge=0)

    def normalised(self) -> Dict[str, float]:
        total = self.betweenness + self.pagerank + self.pass_through + self.amount_dispersion
        if total <= 0:
            raise ValueError("At least one risk weight must be positive")
        return {
            "betweenness": self.betweenness / total,
            "pagerank": self.pagerank / total,
            "pass_through": self.pass_through / total,
            "amount_dispersion": self.amount_dispersion / total,
        }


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


def compute_risk_scores(
    centrality_table: pd.DataFrame,
    node_table: pd.DataFrame,
    pass_through_history: pd.DataFrame,
    nodes_col: str,
    weights: Optional[RiskWeights] = None,
) -> pd.DataFrame:
    """One row per account: its composite risk score and each contributing signal.

    ``centrality_table`` must include the extended metrics - see
    ``src.graphs.centrality.centrality_table(graph, extended=True)``.
    """
    weights = weights or RiskWeights()
    normalised_weights = weights.normalised()

    scores = centrality_table[["NodeNames"]].rename(columns={"NodeNames": "account"})
    scores["betweenness_score"] = percentile_rank(centrality_table["Betweenness_Centrality"])
    scores["pagerank_score"] = percentile_rank(centrality_table["PageRank"])

    cov_by_account = (
        node_table.set_index(nodes_col)["cov"] if "cov" in node_table.columns else pd.Series(dtype=float)
    )
    dispersion_scores = percentile_rank(cov_by_account)
    scores["amount_dispersion_score"] = scores["account"].map(dispersion_scores).fillna(0.0)

    frequency = pass_through_frequency(pass_through_history)
    scores["pass_through_score"] = scores["account"].map(frequency).fillna(0.0)

    scores["risk_score"] = (
        normalised_weights["betweenness"] * scores["betweenness_score"]
        + normalised_weights["pagerank"] * scores["pagerank_score"]
        + normalised_weights["pass_through"] * scores["pass_through_score"]
        + normalised_weights["amount_dispersion"] * scores["amount_dispersion_score"]
    )

    return scores.sort_values("risk_score", ascending=False).reset_index(drop=True)
