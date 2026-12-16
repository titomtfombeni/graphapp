"""Formalised Anti-Money Laundering (AML) & Fraud Key Risk Indicators.

Five Leading KRIs (emerging behavioural/network anomalies) and five Diagnostic
KRIs (structural layering, offshore routing mismatches, and metadata opacity),
grounded in ``amldata`` and the existing graph/temporal/corridor analytics.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence

import networkx as nx
import pandas as pd

from src.config import DBPaths, ModelParams
from src.graphs.centrality import centrality_table
from src.graphs.community import detect_communities, modularity_score
from src.graphs.loading import load_graph_from_store
from src.graphs.temporal import pass_through_history
from src.ingestion import sqlite_store
from src.ingestion.data_quality import InvalidCategoryCheck, MalformedCountryCodeCheck
from src.models.kri import KRICategory, KRIResult, KRIThreshold
from src.transforms.corridors import corridor_summary
from src.transforms.temporal import account_activity_span, split_into_windows

_MAX_DRIVERS = 5


@dataclass
class AMLKRIContext:
    """Computed inputs shared across all AML KRI evaluators."""

    raw_data: pd.DataFrame
    graph: nx.Graph
    centrality: pd.DataFrame
    pass_through_history: pd.DataFrame
    corridors: pd.DataFrame
    modularity: float
    model_params: ModelParams


class AMLKRI(Protocol):
    kri_id: str
    name: str
    category: KRICategory
    description: str
    unit: str
    owner: str
    escalation_action: str
    default_threshold: KRIThreshold

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult: ...


def _make_aml_result(
    kri: AMLKRI,
    value: float,
    drivers: List[str],
    threshold: Optional[KRIThreshold] = None,
) -> KRIResult:
    active = threshold or kri.default_threshold
    return KRIResult(
        kri_id=kri.kri_id,
        name=kri.name,
        domain="aml",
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
# Leading AML KRIs
# ---------------------------------------------------------------------------


class HighBurstEntityKRI:
    kri_id = "aml_burst_entity_rate"
    name = "High-Burst Shell Entity Rate"
    category: KRICategory = "leading"
    description = (
        "Share of accounts with >=3 transactions and burst density >=1.0 tx per active day."
    )
    unit = "%"
    owner = "Financial Crime Monitoring"
    escalation_action = "Queue high-burst accounts for rapid shell/burner KYC review."
    default_threshold = KRIThreshold(amber=0.02, red=0.05)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        mp = context.model_params
        if context.raw_data.empty:
            return _make_aml_result(self, 0.0, [], threshold)
        span = account_activity_span(context.raw_data, mp.source, mp.target, mp.date_field)
        burst = span[(span["transaction_count"] >= 3) & (span["burst_density"] >= 1.0)]
        rate = float(len(burst)) / max(len(span), 1)
        drivers = (
            burst.sort_values(["burst_density", "transaction_count"], ascending=False)["account"]
            .astype(str)
            .tolist()
        )
        return _make_aml_result(self, rate, drivers, threshold)


class HighFanOutVolumeKRI:
    kri_id = "aml_high_fanout_rate"
    name = "High Fan-Out Distributor Volume Share"
    category: KRICategory = "leading"
    description = (
        "Share of total transaction volume originated by payers sending to >=10 distinct "
        "beneficiaries."
    )
    unit = "%"
    owner = "AML Investigations"
    escalation_action = "Inspect high fan-out distributors for smurfing or layering dispersion."
    default_threshold = KRIThreshold(amber=0.15, red=0.30)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        mp = context.model_params
        raw = context.raw_data
        total_vol = float(raw[mp.calc_field].sum())
        if total_vol <= 0:
            return _make_aml_result(self, 0.0, [], threshold)
        fan_out = raw.groupby(mp.source)[mp.target].nunique()
        distributors = fan_out[fan_out >= 10]
        vol = float(raw.loc[raw[mp.source].isin(distributors.index), mp.calc_field].sum())
        top_dist = distributors.sort_values(ascending=False).head(_MAX_DRIVERS)
        drivers = [f"{name} ({int(cnt)} payees)" for name, cnt in top_dist.items()]
        return _make_aml_result(self, vol / total_vol, drivers, threshold)


class Top3CorridorConcentrationKRI:
    kri_id = "aml_corridor_concentration"
    name = "Top-3 Corridor Volume Share"
    category: KRICategory = "leading"
    description = (
        "Share of total transaction volume concentrated in the top 3 jurisdiction corridors."
    )
    unit = "%"
    owner = "Geographic Risk & Sanctions"
    escalation_action = "Apply enhanced corridor monitoring and review correspondent banks."
    default_threshold = KRIThreshold(amber=0.35, red=0.55)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        corridors = context.corridors
        total = float(corridors["total"].sum()) if not corridors.empty else 0.0
        if total <= 0:
            return _make_aml_result(self, 0.0, [], threshold)
        top3 = corridors.head(3)
        share = float(top3["total"].sum()) / total
        drivers = [
            f"{r.source_region}->{r.target_region} (${r.total / 1e6:.1f}M)"
            for r in top3.itertuples(index=False)
        ]
        return _make_aml_result(self, share, drivers, threshold)


class ActivePassThroughRateKRI:
    kri_id = "aml_latest_pass_through_rate"
    name = "Active Window Pass-Through Rate"
    category: KRICategory = "leading"
    description = (
        "Share of accounts flagged as pass-through (inflow ~= outflow) across active windows."
    )
    unit = "%"
    owner = "Transaction Monitoring"
    escalation_action = "Trigger rapid mule/layering alert triage on newly flagged accounts."
    default_threshold = KRIThreshold(amber=0.04, red=0.10)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        hist = context.pass_through_history
        if hist.empty:
            return _make_aml_result(self, 0.0, [], threshold)
        flagged = hist[hist["is_pass_through"]]
        unique_accounts = hist["account"].nunique()
        rate = float(flagged["account"].nunique()) / max(unique_accounts, 1)
        top_pt = (
            flagged.groupby("account")["outflow"]
            .sum()
            .sort_values(ascending=False)
            .head(_MAX_DRIVERS)
        )
        drivers = [str(acc) for acc in top_pt.index]
        return _make_aml_result(self, rate, drivers, threshold)


class TightPassThroughShareKRI:
    kri_id = "aml_tight_pass_through_share"
    name = "Exact-Match Pass-Through Share"
    category: KRICategory = "leading"
    description = (
        "Share of flagged pass-through account-windows with ratio >= 0.95 (near-identical "
        "inflow and outflow within the same window)."
    )
    unit = "%"
    owner = "AML Investigations"
    escalation_action = "Prioritise >=0.95 pass-through entities for SAR narrative evaluation."
    default_threshold = KRIThreshold(amber=0.35, red=0.60)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        hist = context.pass_through_history
        if hist.empty:
            return _make_aml_result(self, 0.0, [], threshold)
        flagged = hist[hist["is_pass_through"]]
        if flagged.empty:
            return _make_aml_result(self, 0.0, [], threshold)
        tight = flagged[flagged["pass_through_ratio"] >= 0.95]
        rate = float(len(tight)) / len(flagged)
        drivers = (
            tight.sort_values("outflow", ascending=False)["account"]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )
        return _make_aml_result(self, rate, drivers, threshold)


# ---------------------------------------------------------------------------
# Diagnostic AML KRIs
# ---------------------------------------------------------------------------


class JurisdictionBankMismatchKRI:
    kri_id = "aml_jurisdiction_bank_mismatch"
    name = "Jurisdiction / Bank-Country Mismatch Share"
    category: KRICategory = "diagnostic"
    description = (
        "Share of transaction volume where payer or beneficiary legal jurisdiction differs "
        "from its bank country (classic offshore transit-banking structure)."
    )
    unit = "%"
    owner = "MLRO / Correspondent Risk"
    escalation_action = "Conduct enhanced due diligence on offshore transit-banking entities."
    default_threshold = KRIThreshold(amber=0.25, red=0.50)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        mp = context.model_params
        raw = context.raw_data
        required = {
            mp.source_region,
            mp.target_region,
            mp.calc_field,
            *mp.country_code_fields,
        }
        if raw.empty or not required.issubset(raw.columns) or len(mp.country_code_fields) < 2:
            return _make_aml_result(self, 0.0, [], threshold)
        total_vol = float(raw[mp.calc_field].sum())
        if total_vol <= 0:
            return _make_aml_result(self, 0.0, [], threshold)

        p_bank, b_bank = mp.country_code_fields[0], mp.country_code_fields[1]
        p_valid = raw[p_bank].astype(str).str.match(r"^[A-Z]{2}$")
        b_valid = raw[b_bank].astype(str).str.match(r"^[A-Z]{2}$")
        mismatch = (p_valid & (raw[mp.source_region] != raw[p_bank])) | (
            b_valid & (raw[mp.target_region] != raw[b_bank])
        )
        vol = float(raw.loc[mismatch, mp.calc_field].sum())
        top_pairs = (
            raw[mismatch]
            .groupby([mp.source_region, p_bank])[mp.calc_field]
            .sum()
            .sort_values(ascending=False)
            .head(_MAX_DRIVERS)
        )
        drivers = [f"{jur} banked in {bank}" for (jur, bank) in top_pairs.index]
        return _make_aml_result(self, vol / total_vol, drivers, threshold)


class PersistentPassThroughVolumeKRI:
    kri_id = "aml_persistent_pass_through_vol"
    name = "Persistent Pass-Through Volume Share"
    category: KRICategory = "diagnostic"
    description = (
        "Share of total volume involving accounts flagged as pass-through in >=2 time windows."
    )
    unit = "%"
    owner = "MLRO"
    escalation_action = "Escalate repeat pass-through intermediaries for network-wide SAR review."
    default_threshold = KRIThreshold(amber=0.05, red=0.15)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        mp = context.model_params
        raw = context.raw_data
        hist = context.pass_through_history
        total_vol = float(raw[mp.calc_field].sum())
        if total_vol <= 0 or hist.empty:
            return _make_aml_result(self, 0.0, [], threshold)
        flagged_counts = hist[hist["is_pass_through"]].groupby("account")["window"].nunique()
        persistent = flagged_counts[flagged_counts >= 2].sort_values(ascending=False)
        if persistent.empty:
            return _make_aml_result(self, 0.0, [], threshold)
        mask = raw[mp.source].isin(persistent.index) | raw[mp.target].isin(persistent.index)
        vol = float(raw.loc[mask, mp.calc_field].sum())
        drivers = [f"{acc} ({int(w)} windows)" for acc, w in persistent.head(_MAX_DRIVERS).items()]
        return _make_aml_result(self, vol / total_vol, drivers, threshold)


class BridgeHubConcentrationKRI:
    kri_id = "aml_bridge_hub_concentration"
    name = "Top-1% Bridge Hub Centrality Share"
    category: KRICategory = "diagnostic"
    description = "Share of total graph betweenness centrality held by the top 1% of accounts."
    unit = "%"
    owner = "Financial Crime Analytics"
    escalation_action = "Perform deep link-analysis around core network bridge intermediaries."
    default_threshold = KRIThreshold(amber=0.30, red=0.50)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        cent = context.centrality
        if cent.empty or "Betweenness_Centrality" not in cent.columns:
            return _make_aml_result(self, 0.0, [], threshold)
        total_bw = float(cent["Betweenness_Centrality"].sum())
        if total_bw <= 0:
            return _make_aml_result(self, 0.0, [], threshold)
        top_k = max(1, int(len(cent) * 0.01))
        top_nodes = cent.nlargest(top_k, "Betweenness_Centrality")
        share = float(top_nodes["Betweenness_Centrality"].sum()) / total_bw
        drivers = top_nodes.head(_MAX_DRIVERS)["NodeNames"].astype(str).tolist()
        return _make_aml_result(self, share, drivers, threshold)


class CommunityModularityKRI:
    kri_id = "aml_community_modularity"
    name = "Network Community Modularity"
    category: KRICategory = "diagnostic"
    description = (
        "Louvain modularity score of the transaction network (>=0.30 indicates structured "
        "clustering; >=0.65 indicates strongly segregated rings)."
    )
    unit = "ratio"
    owner = "Financial Crime Analytics"
    escalation_action = "Inspect highest-density Louvain communities for coordinated AML rings."
    default_threshold = KRIThreshold(amber=0.45, red=0.65)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        drivers = [
            f"Nodes: {context.graph.number_of_nodes():,}",
            f"Edges: {context.graph.number_of_edges():,}",
        ]
        return _make_aml_result(self, context.modularity, drivers, threshold)


class RoutingMetadataOpacityKRI:
    kri_id = "aml_routing_metadata_opacity"
    name = "Routing Metadata Opacity Rate"
    category: KRICategory = "diagnostic"
    description = (
        "Share of transactions with malformed/unrecognised bank country codes or explicitly "
        "invalid entity types."
    )
    unit = "%"
    owner = "Payment Operations & Data Governance"
    escalation_action = "Remediate payment messaging/ETL truncation blocking sanctions screening."
    default_threshold = KRIThreshold(amber=0.05, red=0.15)

    def evaluate(
        self, context: AMLKRIContext, threshold: Optional[KRIThreshold] = None
    ) -> KRIResult:
        raw = context.raw_data
        mp = context.model_params
        if raw.empty:
            return _make_aml_result(self, 0.0, [], threshold)

        affected_any = pd.Series(False, index=raw.index)
        drivers: List[str] = []

        for col in mp.country_code_fields:
            if col in raw.columns:
                issue = MalformedCountryCodeCheck(col).run(raw)
                if issue.affected_rows > 0:
                    vals = raw[col].astype(str)
                    bad = ~(vals.str.match(r"^[A-Z]{2}$") | (vals == "UNKNOWN"))
                    affected_any |= bad
                    drivers.append(f"{col}: {issue.affected_rows:,} rows")

        for col in mp.entity_type_fields:
            if col in raw.columns:
                issue = InvalidCategoryCheck(col).run(raw)
                if issue.affected_rows > 0:
                    affected_any |= raw[col] == "Invalid"
                    drivers.append(f"{col}: {issue.affected_rows:,} rows")

        rate = float(affected_any.mean())
        return _make_aml_result(self, rate, drivers, threshold)


DEFAULT_AML_KRIS: Sequence[AMLKRI] = (
    HighBurstEntityKRI(),
    HighFanOutVolumeKRI(),
    Top3CorridorConcentrationKRI(),
    ActivePassThroughRateKRI(),
    TightPassThroughShareKRI(),
    JurisdictionBankMismatchKRI(),
    PersistentPassThroughVolumeKRI(),
    BridgeHubConcentrationKRI(),
    CommunityModularityKRI(),
    RoutingMetadataOpacityKRI(),
)


def evaluate_aml_kris(
    context: AMLKRIContext,
    kris: Optional[Sequence[AMLKRI]] = None,
    thresholds: Optional[Dict[str, KRIThreshold]] = None,
    category: Optional[KRICategory] = None,
) -> List[KRIResult]:
    """Evaluate all registered AML KRIs with optional threshold overrides and category filter."""
    active = list(kris) if kris is not None else list(DEFAULT_AML_KRIS)
    if category is not None:
        active = [k for k in active if k.category == category]
    overrides = thresholds or {}
    return [kri.evaluate(context, threshold=overrides.get(kri.kri_id)) for kri in active]


def build_aml_kri_context(
    db_paths: DBPaths, model_params: ModelParams, window: str = "M", tolerance: float = 0.1
) -> AMLKRIContext:
    """Load AML raw transactions and graph from SQLite into an ``AMLKRIContext``."""
    graph = load_graph_from_store(db_paths, model_params)
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    centrality = centrality_table(graph, extended=True)
    windows = split_into_windows(raw_data, model_params.date_field, window)
    pt_history = pass_through_history(windows, model_params, tolerance=tolerance)
    corridors = corridor_summary(
        raw_data,
        model_params.source_region,
        model_params.target_region,
        model_params.calc_field,
    )
    communities = detect_communities(graph) if graph.number_of_edges() > 0 else {}
    mod = float(modularity_score(graph, communities)) if communities else 0.0
    return AMLKRIContext(
        raw_data=raw_data,
        graph=graph,
        centrality=centrality,
        pass_through_history=pt_history,
        corridors=corridors,
        modularity=mod,
        model_params=model_params,
    )
