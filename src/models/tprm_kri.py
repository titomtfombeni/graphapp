"""Formalised Third-Party Risk Management (TPRM) Key Risk Indicators.

Five Leading KRIs (early warning before outage/failure) and five Diagnostic KRIs
(structural concentration, visibility gaps, and realised exposure), all grounded
in the operational TPRM tables and dependency graph.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence

import networkx as nx
import pandas as pd

from src.config import TPRMConfig
from src.graphs.tprm import concentration_clusters, load_tprm_graph_from_store
from src.ingestion.tprm_store import TPRMDataset, read_tprm_dataset
from src.models.kri import KRICategory, KRIResult, KRIThreshold
from src.transforms.tprm import (
    cascade_impact_table,
    find_tprm_duplicate_vendors,
    tprm_temporal_summary,
)

_MAX_DRIVERS = 5


@dataclass
class TPRMKRIContext:
    """Computed inputs shared across all TPRM KRI evaluators."""

    dataset: TPRMDataset
    graph: nx.Graph
    cascade: pd.DataFrame
    clusters: pd.DataFrame
    modularity: float
    duplicates: pd.DataFrame
    temporal: Dict[str, pd.DataFrame]


class TPRMKRI(Protocol):
    kri_id: str
    name: str
    category: KRICategory
    description: str
    unit: str
    owner: str
    escalation_action: str
    default_threshold: KRIThreshold

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult: ...


def _make_tprm_result(
    kri: TPRMKRI,
    value: float,
    drivers: List[str],
    threshold: Optional[KRIThreshold] = None,
) -> KRIResult:
    active = threshold or kri.default_threshold
    return KRIResult(
        kri_id=kri.kri_id,
        name=kri.name,
        domain="tprm",
        category=kri.category,
        description=kri.description,
        value=float(value),
        unit=kri.unit,
        amber_threshold=active.amber,
        red_threshold=active.red,
        direction=active.direction,
        rag_status=active.evaluate(float(value)),
        owner=kri.owner,
        escalation_action=kri.escalation_action,
        top_drivers=drivers[:_MAX_DRIVERS],
    )


# ---------------------------------------------------------------------------
# Leading TPRM KRIs
# ---------------------------------------------------------------------------


class LifecycleDeteriorationKRI:
    kri_id = "tprm_lifecycle_deterioration"
    name = "Lifecycle Deterioration Rate"
    category: KRICategory = "leading"
    description = (
        "Share of active vendors in Stressed or Terminal state in the latest observed window."
    )
    unit = "%"
    owner = "Head of TPRM"
    escalation_action = "Trigger formal vendor viability review and activate exit/contingency plan."
    default_threshold = KRIThreshold(amber=0.15, red=0.25)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        vendors = context.dataset.vendors
        stressed_mask = vendors["state"].isin(["Stressed", "Terminal"])
        rate = float(stressed_mask.mean()) if len(vendors) else 0.0
        drivers = (
            vendors[stressed_mask]
            .sort_values("exposure_amount", ascending=False)["legal_name"]
            .astype(str)
            .tolist()
        )
        return _make_tprm_result(self, rate, drivers, threshold)


class PaymentDistressKRI:
    kri_id = "tprm_payment_distress"
    name = "Vendor Payment Distress Ratio"
    category: KRICategory = "leading"
    description = "Share of vendor transactions currently in Disputed or Overdue status."
    unit = "%"
    owner = "Procurement & AP Risk"
    escalation_action = "Audit disputed/overdue vendor invoices for billing or solvency distress."
    default_threshold = KRIThreshold(amber=0.15, red=0.22)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        tx = context.dataset.transactions
        if tx.empty:
            return _make_tprm_result(self, 0.0, [], threshold)
        distressed = tx["status"].isin(["Disputed", "Overdue"])
        rate = float(distressed.mean())
        by_vendor = (
            distressed.groupby(tx["vendor_id"])
            .sum()
            .sort_values(ascending=False)
            .head(_MAX_DRIVERS)
        )
        name_map = context.dataset.vendors.set_index("vendor_id")["legal_name"].to_dict()
        drivers = [f"{name_map.get(vid, vid)} ({int(cnt)})" for vid, cnt in by_vendor.items()]
        return _make_tprm_result(self, rate, drivers, threshold)


class SLABreachExposureKRI:
    kri_id = "tprm_sla_breach_exposure"
    name = "SLA Breach Exposure Share"
    category: KRICategory = "leading"
    description = (
        "Share of portfolio exposure sitting with vendors recording an SLA breach or uptime < 97%."
    )
    unit = "%"
    owner = "Operational Resilience Lead"
    escalation_action = "Enforce SLA remediation milestones and review service-credit triggers."
    default_threshold = KRIThreshold(amber=0.20, red=0.35)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        vendors = context.dataset.vendors
        total_exp = float(vendors["exposure_amount"].sum())
        if total_exp <= 0:
            return _make_tprm_result(self, 0.0, [], threshold)
        breached = vendors["sla_last_breach"].notna() | (vendors["sla_uptime"].fillna(1.0) < 0.97)
        share = float(vendors.loc[breached, "exposure_amount"].sum()) / total_exp
        drivers = (
            vendors[breached]
            .sort_values("exposure_amount", ascending=False)["legal_name"]
            .astype(str)
            .tolist()
        )
        return _make_tprm_result(self, share, drivers, threshold)


class AssuranceGapKRI:
    kri_id = "tprm_assurance_gap"
    name = "High-Criticality Assurance Gap"
    category: KRICategory = "leading"
    description = (
        "Share of High-criticality vendors that are non-compliant or carry open Audit Findings."
    )
    unit = "%"
    owner = "Third-Party Compliance Officer"
    escalation_action = "Freeze scope expansion and mandate overdue SOC2/audit remediation."
    default_threshold = KRIThreshold(amber=0.25, red=0.45)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        vendors = context.dataset.vendors
        high_crit = vendors[vendors["criticality"] == "High"]
        if high_crit.empty:
            return _make_tprm_result(self, 0.0, [], threshold)
        artifacts = context.dataset.artifacts
        audit_vendors = (
            set(artifacts.loc[artifacts["artifact_type"] == "Audit Finding", "vendor_id"])
            if not artifacts.empty
            else set()
        )
        non_comp = ~high_crit["is_compliant"].fillna(False).astype(bool)
        gap_mask = non_comp | high_crit["vendor_id"].isin(audit_vendors)
        rate = float(gap_mask.mean())
        drivers = (
            high_crit[gap_mask]
            .sort_values("exposure_amount", ascending=False)["legal_name"]
            .astype(str)
            .tolist()
        )
        return _make_tprm_result(self, rate, drivers, threshold)


class TailRiskRatioKRI:
    kri_id = "tprm_tail_risk_ratio"
    name = "Portfolio Tail-Risk Ratio (ES95 / Exposure)"
    category: KRICategory = "leading"
    description = "Ratio of portfolio 95% Expected Shortfall (es_95) to total exposure_amount."
    unit = "ratio"
    owner = "Enterprise Risk Committee"
    escalation_action = "Re-evaluate vendor exposure caps and cyber/disruption insurance limits."
    default_threshold = KRIThreshold(amber=0.50, red=0.80)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        vendors = context.dataset.vendors
        total_exp = float(vendors["exposure_amount"].sum())
        if total_exp <= 0 or "es_95" not in vendors.columns:
            return _make_tprm_result(self, 0.0, [], threshold)
        ratio = float(vendors["es_95"].fillna(0.0).sum()) / total_exp
        drivers = (
            vendors.sort_values("es_95", ascending=False)["legal_name"].astype(str).tolist()
        )
        return _make_tprm_result(self, ratio, drivers, threshold)


# ---------------------------------------------------------------------------
# Diagnostic TPRM KRIs
# ---------------------------------------------------------------------------


class FourthPartyMisratingKRI:
    kri_id = "tprm_fp_criticality_misrating"
    name = "Fourth-Party Criticality Mis-Ratings"
    category: KRICategory = "diagnostic"
    description = (
        "Count of Low/Medium-rated fourth parties supporting >=10% of portfolio vendors "
        "or >=10 High-criticality vendors."
    )
    unit = "count"
    owner = "Head of TPRM"
    escalation_action = "Reclassify mis-rated sub-providers to Critical and require direct DDQ."
    default_threshold = KRIThreshold(amber=1.0, red=3.0)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        cascade = context.cascade
        if cascade.empty:
            return _make_tprm_result(self, 0.0, [], threshold)
        mask = cascade["criticality"].isin(["Low", "Medium"]) & (
            (cascade["dependent_vendor_pct"] >= 0.10) | (cascade["critical_vendor_count"] >= 10)
        )
        flagged = cascade[mask].sort_values("blast_radius_exposure", ascending=False)
        drivers = [
            f"{r.legal_name} ({r.criticality}, {r.dependent_vendor_count} vendors)"
            for r in flagged.head(_MAX_DRIVERS).itertuples(index=False)
        ]
        return _make_tprm_result(self, float(len(flagged)), drivers, threshold)


class Top3BlastRadiusShareKRI:
    kri_id = "tprm_top3_blast_radius"
    name = "Top-3 Fourth-Party Blast-Radius Share"
    category: KRICategory = "diagnostic"
    description = (
        "Unique portfolio exposure dependent on the top 3 fourth-party hubs "
        "as a share of total vendor exposure."
    )
    unit = "%"
    owner = "Operational Resilience Lead"
    escalation_action = "Mandate multi-provider diversification for concentrated fourth-party hubs."
    default_threshold = KRIThreshold(amber=0.35, red=0.50)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        vendors = context.dataset.vendors
        total_exp = float(vendors["exposure_amount"].sum())
        if total_exp <= 0 or context.cascade.empty:
            return _make_tprm_result(self, 0.0, [], threshold)
        top3 = context.cascade.head(3)
        top3_ids = set(top3["fourth_party_id"])
        exposed_vendors = set(
            context.dataset.dependencies.loc[
                context.dataset.dependencies["fourth_party_id"].isin(top3_ids), "vendor_id"
            ]
        )
        union_exp = float(
            vendors.loc[vendors["vendor_id"].isin(exposed_vendors), "exposure_amount"].sum()
        )
        drivers = top3["legal_name"].astype(str).tolist()
        return _make_tprm_result(self, union_exp / total_exp, drivers, threshold)


class SubTierBlindSpotKRI:
    kri_id = "tprm_subtier_blindspot"
    name = "Sub-Tier Visibility Blind-Spot Rate"
    category: KRICategory = "diagnostic"
    description = "Share of active vendors with zero mapped fourth-party dependencies."
    unit = "%"
    owner = "TPRM Operations"
    escalation_action = "Require sub-processor disclosure questionnaires from unmapped vendors."
    default_threshold = KRIThreshold(amber=0.02, red=0.05)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        vendors = context.dataset.vendors
        if vendors.empty:
            return _make_tprm_result(self, 0.0, [], threshold)
        mapped = set(context.dataset.dependencies["vendor_id"])
        unmapped = vendors[~vendors["vendor_id"].isin(mapped)]
        rate = float(len(unmapped)) / len(vendors)
        drivers = (
            unmapped.sort_values("exposure_amount", ascending=False)["legal_name"]
            .astype(str)
            .tolist()
        )
        return _make_tprm_result(self, rate, drivers, threshold)


class DuplicateVendorHygieneKRI:
    kri_id = "tprm_entity_hygiene_gap"
    name = "Duplicate Vendor Name Records"
    category: KRICategory = "diagnostic"
    description = (
        "Count of vendor records flagged in exact or fuzzy duplicate legal-name clusters."
    )
    unit = "count"
    owner = "Vendor Master Data Governance"
    escalation_action = "Review candidate clusters and consolidate aggregate exposure limits."
    default_threshold = KRIThreshold(amber=2.0, red=6.0)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        dups = context.duplicates
        if dups.empty:
            return _make_tprm_result(self, 0.0, [], threshold)
        drivers = list(dict.fromkeys(dups["legal_name"].astype(str).tolist()))
        return _make_tprm_result(self, float(len(dups)), drivers, threshold)


class RealisedIncidentLossKRI:
    kri_id = "tprm_realised_incident_rate"
    name = "Realised Incident Impact vs Expected Loss"
    category: KRICategory = "diagnostic"
    description = "Total realised event impact_zar divided by portfolio expected_loss."
    unit = "%"
    owner = "Operational Risk Committee"
    escalation_action = "Conduct post-incident root-cause review across highest-loss event types."
    default_threshold = KRIThreshold(amber=0.005, red=0.02)

    def evaluate(
        self, context: TPRMKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        events = context.dataset.events
        total_el = float(context.dataset.vendors["expected_loss"].sum())
        if events.empty or total_el <= 0:
            return _make_tprm_result(self, 0.0, [], threshold)
        ratio = float(events["impact_zar"].sum()) / total_el
        top_types = (
            events.groupby("event_type")["impact_zar"]
            .sum()
            .sort_values(ascending=False)
            .head(_MAX_DRIVERS)
        )
        drivers = [f"{et} (R{amt / 1e6:.2f}M)" for et, amt in top_types.items()]
        return _make_tprm_result(self, ratio, drivers, threshold)


DEFAULT_TPRM_KRIS: Sequence[TPRMKRI] = (
    LifecycleDeteriorationKRI(),
    PaymentDistressKRI(),
    SLABreachExposureKRI(),
    AssuranceGapKRI(),
    TailRiskRatioKRI(),
    FourthPartyMisratingKRI(),
    Top3BlastRadiusShareKRI(),
    SubTierBlindSpotKRI(),
    DuplicateVendorHygieneKRI(),
    RealisedIncidentLossKRI(),
)


def evaluate_tprm_kris(
    context: TPRMKRIContext,
    kris: Optional[Sequence[TPRMKRI]] = None,
    thresholds: Optional[Dict[str, KRIThreshold]] = None,
    category: Optional[KRICategory] = None,
) -> List[KRIResult]:
    """Evaluate all registered TPRM KRIs with optional threshold overrides and category filter."""
    active = list(kris) if kris is not None else list(DEFAULT_TPRM_KRIS)
    if category is not None:
        active = [k for k in active if k.category == category]
    overrides = thresholds or {}
    return [kri.evaluate(context, threshold=overrides.get(kri.kri_id)) for kri in active]


def build_tprm_kri_context(config: TPRMConfig, window: str = "Q") -> TPRMKRIContext:
    """Load TPRM tables and dependency graph from SQLite into a ``TPRMKRIContext``."""
    dataset = read_tprm_dataset(config)
    graph = load_tprm_graph_from_store(config)
    cascade = cascade_impact_table(dataset.dependencies, dataset.vendors, dataset.fourth_parties)
    clusters, _, modularity = concentration_clusters(graph, dataset.vendors, dataset.fourth_parties)
    duplicates = find_tprm_duplicate_vendors(dataset.vendors, threshold=85.0)
    temporal = tprm_temporal_summary(
        dataset.events, dataset.transactions, dataset.lifecycle_transitions, window=window
    )
    return TPRMKRIContext(
        dataset=dataset,
        graph=graph,
        cascade=cascade,
        clusters=clusters,
        modularity=modularity,
        duplicates=duplicates,
        temporal=temporal,
    )
