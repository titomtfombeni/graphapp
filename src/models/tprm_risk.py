"""Composite, explainable Third-Party Risk Management (TPRM) vendor risk score.

Follows the exact same ``Protocol`` + ``percentile_rank`` + ``RiskWeights``
pattern as ``src.models.risk_scoring``: every vendor's composite score
decomposes back into its transparent signal columns so a TPRM analyst can see
*why* a vendor was prioritised.
"""

from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import pandas as pd

from src.models.risk_scoring import RiskWeights, percentile_rank

_CRITICALITY_MULTIPLIER = {"Critical": 4.0, "High": 3.0, "Medium": 2.0, "Low": 1.0}


@dataclass
class TPRMRiskContext:
    """Inputs available to any ``TPRMRiskSignal``."""

    vendors: pd.DataFrame
    fourth_parties: pd.DataFrame
    dependencies: pd.DataFrame
    fourth_party_centrality: pd.DataFrame
    events: pd.DataFrame
    transactions: pd.DataFrame
    artifacts: pd.DataFrame
    lifecycle_transitions: pd.DataFrame


class TPRMRiskSignal(Protocol):
    """A single named TPRM risk factor returning a Series indexed by ``vendor_id``."""

    name: str

    def compute(self, context: TPRMRiskContext) -> pd.Series: ...


class FourthPartyConcentrationSignal:
    """Exposure to heavily-shared and high-criticality fourth-party hubs.

    For each vendor, sums ``degree_centrality * criticality_weight`` across all
    fourth parties it depends on, then percentile-ranks across vendors.
    """

    name = "fourth_party_concentration"

    def compute(self, context: TPRMRiskContext) -> pd.Series:
        if context.dependencies.empty or context.fourth_party_centrality.empty:
            return pd.Series(dtype=float)
        fp_weights = context.fourth_party_centrality.copy()
        fp_weights["_crit_w"] = (
            fp_weights["criticality"].map(_CRITICALITY_MULTIPLIER).fillna(1.0)
        )
        fp_weights["_hub_risk"] = fp_weights["degree_centrality"] * fp_weights["_crit_w"]

        merged = context.dependencies.merge(
            fp_weights[["fourth_party_id", "_hub_risk"]],
            on="fourth_party_id",
            how="inner",
        )
        raw = merged.groupby("vendor_id")["_hub_risk"].sum()
        return percentile_rank(raw)


class FinancialExposureSignal:
    """Financial materiality combining contract exposure and expected loss."""

    name = "financial_exposure"

    def compute(self, context: TPRMRiskContext) -> pd.Series:
        vendors = context.vendors.set_index("vendor_id")
        exp_rank = percentile_rank(vendors["exposure_amount"])
        loss_rank = percentile_rank(vendors["expected_loss"])
        return 0.5 * (exp_rank + loss_rank)


class IncidentSeveritySignal:
    """Historical operational, cyber, compliance, and sanctions incident severity."""

    name = "incident_severity"

    def compute(self, context: TPRMRiskContext) -> pd.Series:
        if context.events.empty:
            return pd.Series(dtype=float)
        ev = context.events.groupby("vendor_id").agg(
            sev=("severity_score", "sum"),
            impact=("impact_zar", "sum"),
        )
        combined = 0.5 * percentile_rank(ev["sev"]) + 0.5 * percentile_rank(ev["impact"])
        return combined


class SLADegradationSignal:
    """Operational SLA stress: low uptime, slow response latency, and recent breaches."""

    name = "sla_degradation"

    def compute(self, context: TPRMRiskContext) -> pd.Series:
        vendors = context.vendors.set_index("vendor_id")
        downtime = 1.0 - vendors["sla_uptime"].fillna(1.0)
        latency = vendors["sla_response_ms"].fillna(0.0)
        breached = vendors["sla_last_breach"].notna().astype(float)
        return (
            0.4 * percentile_rank(downtime)
            + 0.4 * percentile_rank(latency)
            + 0.2 * breached
        )


class PaymentDistressSignal:
    """Fraction of a vendor's invoices/transactions in Disputed or Overdue status."""

    name = "payment_distress"

    def compute(self, context: TPRMRiskContext) -> pd.Series:
        if context.transactions.empty:
            return pd.Series(dtype=float)
        distressed = context.transactions["status"].isin(["Disputed", "Overdue"]).astype(float)
        rate = distressed.groupby(context.transactions["vendor_id"]).mean()
        return percentile_rank(rate)


class GovernanceStressSignal:
    """Compliance failures, lifecycle deterioration (Stressed/Terminal), and audit findings."""

    name = "governance_stress"

    def compute(self, context: TPRMRiskContext) -> pd.Series:
        vendors = context.vendors.set_index("vendor_id")
        non_compliant = (~vendors["is_compliant"].fillna(False).astype(bool)).astype(float)

        # Share of lifecycle transitions in Stressed or Terminal state
        if context.lifecycle_transitions.empty:
            stress_rate = pd.Series(0.0, index=vendors.index)
        else:
            stressed = context.lifecycle_transitions["state"].isin(["Stressed", "Terminal"]).astype(
                float
            )
            stress_rate = (
                stressed.groupby(context.lifecycle_transitions["vendor_id"])
                .mean()
                .reindex(vendors.index, fill_value=0.0)
            )

        # Audit finding counts from artifacts
        if context.artifacts.empty:
            audit_rank = pd.Series(0.0, index=vendors.index)
        else:
            audits = (
                context.artifacts[context.artifacts["artifact_type"] == "Audit Finding"]
                .groupby("vendor_id")["artifact_id"]
                .count()
                .reindex(vendors.index, fill_value=0)
            )
            audit_rank = percentile_rank(audits)

        return 0.4 * non_compliant + 0.35 * percentile_rank(stress_rate) + 0.25 * audit_rank


DEFAULT_TPRM_SIGNALS: Sequence[TPRMRiskSignal] = (
    FourthPartyConcentrationSignal(),
    FinancialExposureSignal(),
    IncidentSeveritySignal(),
    SLADegradationSignal(),
    PaymentDistressSignal(),
    GovernanceStressSignal(),
)


def compute_tprm_risk_scores(
    context: TPRMRiskContext,
    signals: Optional[Sequence[TPRMRiskSignal]] = None,
    weights: Optional[RiskWeights] = None,
) -> pd.DataFrame:
    """One row per vendor: composite ``risk_score`` and each signal's contribution."""
    active_signals = list(signals) if signals is not None else list(DEFAULT_TPRM_SIGNALS)
    if not active_signals:
        raise ValueError("At least one TPRM risk signal is required")
    weights = weights or RiskWeights()

    scores = context.vendors[
        ["vendor_id", "legal_name", "sector", "criticality", "state", "exposure_amount"]
    ].copy()

    signal_columns = {}
    for signal in active_signals:
        raw_scores = signal.compute(context)
        column = f"{signal.name}_score"
        scores[column] = scores["vendor_id"].map(raw_scores).fillna(0.0)
        signal_columns[signal.name] = column

    signal_weights = {signal.name: weights.weight_for(signal.name) for signal in active_signals}
    total_weight = sum(signal_weights.values())
    if total_weight <= 0:
        raise ValueError("At least one signal weight must be positive")

    scores["risk_score"] = sum(
        (signal_weights[signal.name] / total_weight) * scores[signal_columns[signal.name]]
        for signal in active_signals
    )

    return scores.sort_values("risk_score", ascending=False).reset_index(drop=True)
