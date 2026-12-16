"""Pure DataFrame transforms for Third-Party Risk Management (TPRM) analytics.

No NetworkX or I/O here - mirrors the ``src.transforms`` layering used for AML
and reuses shared transforms (``corridor_summary``, ``assign_time_window``,
``find_candidate_duplicate_pairs``) wherever possible.
"""

from typing import Dict

import pandas as pd

from src.graphs.entity_resolution import cluster_duplicate_candidates
from src.transforms.corridors import corridor_summary
from src.transforms.entity_resolution import find_candidate_duplicate_pairs
from src.transforms.temporal import assign_time_window

VALID_CORRIDOR_SLICES: Dict[str, tuple[str, str]] = {
    "sector_to_fp_type": ("vendor_sector", "fourth_party_type"),
    "service_to_fp": ("vendor_service_category", "fourth_party_name"),
    "country_to_fp_type": ("vendor_country", "fourth_party_type"),
    "sector_to_fp": ("vendor_sector", "fourth_party_name"),
}


def build_tprm_edge_table(
    dependencies: pd.DataFrame,
    vendors: pd.DataFrame,
    fourth_parties: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich vendor -> fourth-party dependency edges with entity metadata and exposure."""
    vendor_cols = vendors[
        [
            "vendor_id",
            "legal_name",
            "sector",
            "service_category",
            "country",
            "criticality",
            "state",
            "exposure_amount",
            "expected_loss",
        ]
    ].rename(
        columns={
            "legal_name": "vendor_name",
            "sector": "vendor_sector",
            "service_category": "vendor_service_category",
            "country": "vendor_country",
            "criticality": "vendor_criticality",
            "state": "vendor_state",
        }
    )
    fp_cols = fourth_parties[
        ["fourth_party_id", "legal_name", "type", "criticality"]
    ].rename(
        columns={
            "legal_name": "fourth_party_name",
            "type": "fourth_party_type",
            "criticality": "fourth_party_criticality",
        }
    )
    edges = (
        dependencies.drop_duplicates(subset=["vendor_id", "fourth_party_id"])
        .merge(vendor_cols, on="vendor_id", how="inner")
        .merge(fp_cols, on="fourth_party_id", how="inner")
    )
    return edges.reset_index(drop=True)


def build_tprm_node_table(
    vendors: pd.DataFrame,
    fourth_parties: pd.DataFrame,
    dependencies: pd.DataFrame,
    events: pd.DataFrame,
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Unified node table combining third-party vendors and fourth-party sub-providers."""
    # Event aggregates per vendor
    if events.empty:
        ev_agg = pd.DataFrame(
            columns=["vendor_id", "event_count", "event_severity_sum", "event_impact_total"]
        )
    else:
        ev_agg = (
            events.groupby("vendor_id", as_index=False)
            .agg(
                event_count=("event_id", "count"),
                event_severity_sum=("severity_score", "sum"),
                event_impact_total=("impact_zar", "sum"),
            )
        )

    # Transaction distress rates per vendor
    if transactions.empty:
        tx_agg = pd.DataFrame(
            columns=["vendor_id", "tx_count", "disputed_tx_rate", "overdue_tx_rate"]
        )
    else:
        tx_flags = transactions.assign(
            _disputed=(transactions["status"] == "Disputed").astype(float),
            _overdue=(transactions["status"] == "Overdue").astype(float),
        )
        tx_agg = tx_flags.groupby("vendor_id", as_index=False).agg(
            tx_count=("transaction_id", "count"),
            disputed_tx_rate=("_disputed", "mean"),
            overdue_tx_rate=("_overdue", "mean"),
        )

    vendor_nodes = (
        vendors.merge(ev_agg, on="vendor_id", how="left")
        .merge(tx_agg, on="vendor_id", how="left")
        .assign(
            node_id=lambda df: df["vendor_id"],
            label=lambda df: df["legal_name"],
            node_type="vendor",
            category=lambda df: df["sector"],
        )
    )
    for col in [
        "event_count",
        "event_severity_sum",
        "event_impact_total",
        "tx_count",
        "disputed_tx_rate",
        "overdue_tx_rate",
    ]:
        vendor_nodes[col] = vendor_nodes[col].fillna(0.0)

    # Fourth-party exposure/blast-radius summary for node attributes
    blast = cascade_impact_table(dependencies, vendors, fourth_parties)
    fp_nodes = fourth_parties.merge(
        blast[
            [
                "fourth_party_id",
                "dependent_vendor_count",
                "blast_radius_exposure",
                "blast_radius_expected_loss",
            ]
        ],
        on="fourth_party_id",
        how="left",
    ).assign(
        node_id=lambda df: df["fourth_party_id"],
        label=lambda df: df["legal_name"],
        node_type="fourth_party",
        category=lambda df: df["type"],
        state="Active",
        exposure_amount=lambda df: df["blast_radius_exposure"].fillna(0.0),
        expected_loss=lambda df: df["blast_radius_expected_loss"].fillna(0.0),
        sla_uptime=1.0,
        is_compliant=True,
        event_count=0.0,
        event_severity_sum=0.0,
        event_impact_total=0.0,
        tx_count=0.0,
        disputed_tx_rate=0.0,
        overdue_tx_rate=0.0,
        country="Multi-Region",
        service_category=lambda df: df["type"],
    )

    shared_cols = [
        "node_id",
        "label",
        "node_type",
        "category",
        "service_category",
        "country",
        "criticality",
        "state",
        "exposure_amount",
        "expected_loss",
        "sla_uptime",
        "is_compliant",
        "event_count",
        "event_severity_sum",
        "event_impact_total",
        "tx_count",
        "disputed_tx_rate",
        "overdue_tx_rate",
    ]
    return pd.concat(
        [vendor_nodes[shared_cols], fp_nodes[shared_cols]], ignore_index=True
    )


def cascade_impact_table(
    dependencies: pd.DataFrame,
    vendors: pd.DataFrame,
    fourth_parties: pd.DataFrame,
) -> pd.DataFrame:
    """Fourth-party failure blast radius: dependent vendor count, exposure, and expected loss."""
    total_vendors = max(len(vendors), 1)
    merged = (
        dependencies.drop_duplicates(subset=["vendor_id", "fourth_party_id"])
        .merge(
            vendors[["vendor_id", "exposure_amount", "expected_loss", "criticality"]],
            on="vendor_id",
            how="inner",
        )
        .assign(_is_high_crit=lambda df: (df["criticality"] == "High").astype(int))
    )

    if merged.empty:
        grouped = pd.DataFrame(
            columns=[
                "fourth_party_id",
                "dependent_vendor_count",
                "critical_vendor_count",
                "blast_radius_exposure",
                "blast_radius_expected_loss",
            ]
        )
    else:
        grouped = merged.groupby("fourth_party_id", as_index=False).agg(
            dependent_vendor_count=("vendor_id", "nunique"),
            critical_vendor_count=("_is_high_crit", "sum"),
            blast_radius_exposure=("exposure_amount", "sum"),
            blast_radius_expected_loss=("expected_loss", "sum"),
        )

    result = fourth_parties[["fourth_party_id", "legal_name", "type", "criticality"]].merge(
        grouped, on="fourth_party_id", how="left"
    )
    result["dependent_vendor_count"] = result["dependent_vendor_count"].fillna(0).astype(int)
    result["critical_vendor_count"] = result["critical_vendor_count"].fillna(0).astype(int)
    result["blast_radius_exposure"] = result["blast_radius_exposure"].fillna(0.0)
    result["blast_radius_expected_loss"] = result["blast_radius_expected_loss"].fillna(0.0)
    result["dependent_vendor_pct"] = result["dependent_vendor_count"] / total_vendors

    return result.sort_values("blast_radius_exposure", ascending=False).reset_index(drop=True)


def vendor_exposure_corridors(
    edge_table: pd.DataFrame,
    slice_name: str = "sector_to_fp_type",
) -> pd.DataFrame:
    """Aggregate exposure flows between vendor attributes and fourth-party attributes.

    Delegates directly to ``corridor_summary`` so the Sankey renderer works unchanged.
    """
    if slice_name not in VALID_CORRIDOR_SLICES:
        valid = ", ".join(sorted(VALID_CORRIDOR_SLICES))
        raise ValueError(f"Unknown corridor slice '{slice_name}'. Valid options: {valid}")
    source_col, target_col = VALID_CORRIDOR_SLICES[slice_name]
    return corridor_summary(edge_table, source_col, target_col, "exposure_amount")


def tprm_temporal_summary(
    events: pd.DataFrame,
    transactions: pd.DataFrame,
    lifecycle_transitions: pd.DataFrame,
    window: str = "Q",
) -> Dict[str, pd.DataFrame]:
    """Windowed incident impact, payment distress, and lifecycle state trajectories."""
    # 1. Incidents per window
    if events.empty:
        incidents_df = pd.DataFrame(
            columns=["window", "event_count", "avg_severity", "total_impact_zar"]
        )
    else:
        ev_w = assign_time_window(events, "timestamp", window=window)
        incidents_df = (
            ev_w.groupby("time_window", as_index=False)
            .agg(
                event_count=("event_id", "count"),
                avg_severity=("severity_score", "mean"),
                total_impact_zar=("impact_zar", "sum"),
            )
            .rename(columns={"time_window": "window"})
            .sort_values("window")
            .reset_index(drop=True)
        )

    # 2. Payment distress per window
    if transactions.empty:
        payments_df = pd.DataFrame(
            columns=["window", "tx_count", "total_amount_zar", "overdue_rate", "disputed_rate"]
        )
    else:
        tx_w = assign_time_window(transactions, "timestamp", window=window).assign(
            _overdue=lambda df: (df["status"] == "Overdue").astype(float),
            _disputed=lambda df: (df["status"] == "Disputed").astype(float),
        )
        payments_df = (
            tx_w.groupby("time_window", as_index=False)
            .agg(
                tx_count=("transaction_id", "count"),
                total_amount_zar=("amount_zar", "sum"),
                overdue_rate=("_overdue", "mean"),
                disputed_rate=("_disputed", "mean"),
            )
            .rename(columns={"time_window": "window"})
            .sort_values("window")
            .reset_index(drop=True)
        )

    # 3. Lifecycle state mix per window
    state_cols = ["Stable", "Monitored", "Stressed", "Terminal"]
    if lifecycle_transitions.empty:
        lifecycle_df = pd.DataFrame(columns=["window", *state_cols])
    else:
        lt_w = assign_time_window(lifecycle_transitions, "timestamp", window=window)
        pivoted = (
            lt_w.groupby(["time_window", "state"])["vendor_id"]
            .nunique()
            .unstack(fill_value=0)
            .reindex(columns=state_cols, fill_value=0)
            .reset_index()
            .rename(columns={"time_window": "window"})
            .sort_values("window")
            .reset_index(drop=True)
        )
        pivoted.columns.name = None
        lifecycle_df = pivoted

    return {
        "incidents": incidents_df,
        "payments": payments_df,
        "lifecycle": lifecycle_df,
    }


def find_tprm_duplicate_vendors(
    vendors: pd.DataFrame, threshold: float = 85.0
) -> pd.DataFrame:
    """Surface both exact-name duplicates (distinct vendor_ids sharing one legal_name)
    and fuzzy near-duplicate vendor legal names for human review."""
    records = []
    cluster_offset = 0

    # Exact duplicate legal names across multiple vendor_ids
    dup_names = vendors[vendors["legal_name"].duplicated(keep=False)].sort_values("legal_name")
    for legal_name, group in dup_names.groupby("legal_name"):
        for row in group.itertuples(index=False):
            records.append(
                {
                    "cluster_id": cluster_offset,
                    "match_type": "exact_name",
                    "vendor_id": str(row.vendor_id),
                    "legal_name": str(legal_name),
                    "canonical_name": str(legal_name),
                    "sector": str(row.sector),
                    "country": str(row.country),
                    "exposure_amount": float(row.exposure_amount),
                    "cluster_size": len(group),
                }
            )
        cluster_offset += 1

    # Fuzzy near-duplicate legal names
    pairs = find_candidate_duplicate_pairs(vendors["legal_name"].astype(str).tolist(), threshold)
    if not pairs.empty:
        clustered = cluster_duplicate_candidates(pairs)
        exposure_by_name = vendors.groupby("legal_name")["exposure_amount"].sum()
        canonical_map = (
            clustered.assign(_exp=clustered["name"].map(exposure_by_name).fillna(0.0))
            .sort_values(["cluster_id", "_exp"], ascending=[True, False])
            .groupby("cluster_id")["name"]
            .first()
        )
        for row in clustered.itertuples(index=False):
            matched_vendors = vendors[vendors["legal_name"] == row.name]
            cid = int(row.cluster_id) + cluster_offset
            canon = str(canonical_map[row.cluster_id])
            for vrow in matched_vendors.itertuples(index=False):
                records.append(
                    {
                        "cluster_id": cid,
                        "match_type": "fuzzy_name",
                        "vendor_id": str(vrow.vendor_id),
                        "legal_name": str(vrow.legal_name),
                        "canonical_name": canon,
                        "sector": str(vrow.sector),
                        "country": str(vrow.country),
                        "exposure_amount": float(vrow.exposure_amount),
                        "cluster_size": int(row.cluster_size),
                    }
                )

    columns = [
        "cluster_id",
        "match_type",
        "vendor_id",
        "legal_name",
        "canonical_name",
        "sector",
        "country",
        "exposure_amount",
        "cluster_size",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(records, columns=columns)
        .sort_values(["cluster_id", "exposure_amount"], ascending=[True, False])
        .reset_index(drop=True)
    )
