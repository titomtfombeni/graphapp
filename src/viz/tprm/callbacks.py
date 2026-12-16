"""Thin Dash callbacks for the TPRM dashboard tab.

No analysis logic lives here - only reshaping between ``src`` functions and
Dash component payloads.
"""

from typing import Any, Dict, List, Optional, Tuple

import dash
import pandas as pd

from src.config import TPRMConfig
from src.graphs.loading import GraphNotBuiltError
from src.graphs.styling import colour_scale_by_value, graph_layout
from src.graphs.tprm import (
    concentration_clusters,
    fourth_party_centrality_table,
    load_tprm_graph_from_store,
)
from src.ingestion import sqlite_store
from src.ingestion.tprm_quality import run_tprm_quality_report
from src.ingestion.tprm_store import read_tprm_dataset
from src.models.tprm_risk import TPRMRiskContext, compute_tprm_risk_scores
from src.tprm_pipeline import TPRMPipeline
from src.transforms.tprm import (
    cascade_impact_table,
    find_tprm_duplicate_vendors,
    tprm_temporal_summary,
    vendor_exposure_corridors,
)
from src.viz.figures import build_corridor_sankey_figure, empty_figure
from src.viz.tprm.figures import (
    build_cascade_bar_figure,
    build_tprm_incidents_figure,
    build_tprm_lifecycle_figure,
    build_tprm_network_figure,
    build_tprm_payments_figure,
)

_CRITICALITY_COLOURS = {
    "Critical": "#B2182B",
    "High": "#EF8A62",
    "Medium": "#FDDBC7",
    "Low": "#67A9CF",
}


def get_tprm_settings() -> TPRMConfig:
    return TPRMConfig()


def _table_columns(rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    if not rows:
        return []
    return [{"name": key, "id": key} for key in rows[0]]


def load_tprm_graph(
    run_clicks: Optional[int], load_clicks: Optional[int]
) -> Tuple[Optional[dict], str, List[Dict[str, str]]]:
    """Optionally run the TPRM pipeline, then compute graph, cascade, clusters, and risk scores."""
    config = get_tprm_settings()
    if dash.ctx.triggered_id == "tprm-run-pipeline-btn":
        TPRMPipeline(config).run()

    try:
        graph = load_tprm_graph_from_store(config)
        dataset = read_tprm_dataset(config)
    except (GraphNotBuiltError, Exception) as exc:
        return None, str(exc), [{"label": "All sectors", "value": "ALL"}]

    positions = graph_layout(graph, layout="spring")
    fp_centrality = fourth_party_centrality_table(
        graph, dataset.fourth_parties, total_vendors=len(dataset.vendors)
    )
    cascade = cascade_impact_table(dataset.dependencies, dataset.vendors, dataset.fourth_parties)
    clusters_df, community_map, modularity = concentration_clusters(
        graph, dataset.vendors, dataset.fourth_parties
    )
    risk_context = TPRMRiskContext(
        vendors=dataset.vendors,
        fourth_parties=dataset.fourth_parties,
        dependencies=dataset.dependencies,
        fourth_party_centrality=fp_centrality,
        events=dataset.events,
        transactions=dataset.transactions,
        artifacts=dataset.artifacts,
        lifecycle_transitions=dataset.lifecycle_transitions,
    )
    risk_df = compute_tprm_risk_scores(risk_context)
    risk_lookup = dict(zip(risk_df["vendor_id"], risk_df["risk_score"], strict=True))

    nodes_payload = []
    for node_id, attrs in graph.nodes(data=True):
        deg = int(graph.degree(node_id))
        node_type = str(attrs.get("node_type", "vendor"))
        risk_val = float(risk_lookup.get(node_id, 0.0))
        label = str(attrs.get("label", node_id))
        category = str(attrs.get("category", ""))
        criticality = str(attrs.get("criticality", "Low"))
        exposure = float(attrs.get("exposure_amount", 0.0))
        hover = (
            f"<b>{label}</b> ({'4th Party' if node_type == 'fourth_party' else 'Vendor'})<br>"
            f"Category/Sector: {category}<br>"
            f"Criticality: {criticality} | Connections: {deg}<br>"
            f"Exposure: R{exposure:,.0f}"
        )
        if node_type == "vendor":
            hover += f"<br>Composite Risk Score: {risk_val:.3f}"
        nodes_payload.append(
            {
                "node_id": str(node_id),
                "label": label,
                "node_type": node_type,
                "category": category,
                "criticality": criticality,
                "degree": deg,
                "exposure_amount": exposure,
                "risk_score": risk_val,
                "community": int(community_map.get(node_id, -1)),
                "hover": hover,
            }
        )

    cascade_merged = cascade.merge(
        fp_centrality[["fourth_party_id", "betweenness_centrality", "eigenvector_centrality"]],
        on="fourth_party_id",
        how="left",
    )

    sectors = sorted(dataset.vendors["sector"].dropna().astype(str).unique().tolist())
    sector_options = [{"label": "All sectors", "value": "ALL"}] + [
        {"label": s, "value": s} for s in sectors
    ]

    payload = {
        "nodes": nodes_payload,
        "edges": [[str(u), str(v)] for u, v in graph.edges()],
        "positions": {str(n): [float(pos[0]), float(pos[1])] for n, pos in positions.items()},
        "risk_table": risk_df.round(4).to_dict(orient="records"),
        "cascade_table": cascade_merged.round(4).to_dict(orient="records"),
        "clusters_table": clusters_df.round(2).to_dict(orient="records"),
        "summary": {
            "vendors": len(dataset.vendors),
            "fourth_parties": len(dataset.fourth_parties),
            "edges": graph.number_of_edges(),
            "total_exposure": float(dataset.vendors["exposure_amount"].sum()),
            "total_expected_loss": float(dataset.vendors["expected_loss"].sum()),
            "clusters": len(clusters_df),
            "modularity": round(modularity, 3),
        },
    }
    status = (
        f"Loaded {len(dataset.vendors)} vendors, {len(dataset.fourth_parties)} fourth parties, "
        f"{graph.number_of_edges()} dependencies, {len(clusters_df)} concentration clusters."
    )
    return payload, status, sector_options


def render_tprm_network(
    store_data: Optional[dict],
    colour_by: str,
    sector_filter: str,
    min_degree: int,
):
    if not store_data:
        return empty_figure("Click 'Load TPRM graph' to visualise vendor dependencies")

    nodes = store_data["nodes"]
    visible_nodes = [
        n
        for n in nodes
        if n["degree"] >= min_degree
        and (
            sector_filter == "ALL"
            or n["node_type"] == "fourth_party"
            or n["category"] == sector_filter
        )
    ]
    visible_ids = {n["node_id"] for n in visible_nodes}
    visible_edges = [
        (u, v) for u, v in store_data["edges"] if u in visible_ids and v in visible_ids
    ]

    if colour_by == "node_type":
        colours = {
            n["node_id"]: ("#D95F02" if n["node_type"] == "fourth_party" else "#1B9E77")
            for n in visible_nodes
        }
    elif colour_by == "criticality":
        colours = {
            n["node_id"]: _CRITICALITY_COLOURS.get(n["criticality"], "#888888")
            for n in visible_nodes
        }
    elif colour_by == "community":
        vals = {n["node_id"]: float(n["community"]) for n in visible_nodes}
        colours = colour_scale_by_value(vals, "viridis")
    else:
        vals = {n["node_id"]: float(n["risk_score"]) for n in visible_nodes}
        colours = colour_scale_by_value(vals, "plasma")

    positions = {k: (v[0], v[1]) for k, v in store_data["positions"].items()}
    return build_tprm_network_figure(visible_nodes, visible_edges, positions, colours)


def render_tprm_summary(store_data: Optional[dict]) -> str:
    if not store_data:
        return "No TPRM graph loaded yet."
    s = store_data["summary"]
    return (
        f"Vendors: {s['vendors']} | Fourth parties: {s['fourth_parties']} | "
        f"Dependencies: {s['edges']} | Total exposure: R{s['total_exposure']:,.0f} | "
        f"Expected loss: R{s['total_expected_loss']:,.0f} | "
        f"Clusters: {s['clusters']} (modularity {s['modularity']:.3f})"
    )


def render_tprm_risk_table(
    store_data: Optional[dict],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    if not store_data:
        return [], []
    rows = store_data["risk_table"]
    return rows, _table_columns(rows)


def render_tprm_cascade(
    store_data: Optional[dict],
) -> Tuple[
    Any,
    List[Dict[str, Any]],
    List[Dict[str, str]],
    List[Dict[str, Any]],
    List[Dict[str, str]],
]:
    if not store_data:
        return empty_figure("Load TPRM graph to view fourth-party blast radius"), [], [], [], []
    cascade_rows = store_data["cascade_table"]
    cluster_rows = store_data["clusters_table"]
    fig = build_cascade_bar_figure(cascade_rows)
    return (
        fig,
        cascade_rows,
        _table_columns(cascade_rows),
        cluster_rows,
        _table_columns(cluster_rows),
    )


def load_tprm_corridors(
    n_clicks: Optional[int], slice_name: str
) -> List[Dict[str, Any]]:
    config = get_tprm_settings()
    try:
        edge_table = sqlite_store.read_table(
            config.db_url, config.edge_data_table, config.max_rows
        )
    except Exception:
        return []
    corridors = vendor_exposure_corridors(edge_table, slice_name=slice_name)
    return corridors.to_dict(orient="records")


def render_tprm_corridor_sankey(corridor_rows: Optional[List[Dict[str, Any]]], value_field: str):
    if not corridor_rows:
        return empty_figure("Click 'Load corridors' to render exposure flows")
    return build_corridor_sankey_figure(pd.DataFrame(corridor_rows), value_field=value_field)


def load_tprm_temporal(n_clicks: Optional[int], window: str) -> Optional[Dict[str, Any]]:
    config = get_tprm_settings()
    try:
        dataset = read_tprm_dataset(config)
    except Exception:
        return None
    summary = tprm_temporal_summary(
        dataset.events, dataset.transactions, dataset.lifecycle_transitions, window=window
    )
    return {k: df.round(4).to_dict(orient="records") for k, df in summary.items()}


def render_tprm_temporal(temporal_data: Optional[Dict[str, Any]]):
    if not temporal_data:
        msg = "Click 'Load temporal trends' to compute timelines"
        return empty_figure(msg), empty_figure(msg), empty_figure(msg)
    return (
        build_tprm_incidents_figure(temporal_data["incidents"]),
        build_tprm_lifecycle_figure(temporal_data["lifecycle"]),
        build_tprm_payments_figure(temporal_data["payments"]),
    )


def load_tprm_duplicates(n_clicks: Optional[int], threshold: float) -> List[Dict[str, Any]]:
    config = get_tprm_settings()
    try:
        dataset = read_tprm_dataset(config)
    except Exception:
        return []
    dups = find_tprm_duplicate_vendors(dataset.vendors, threshold=float(threshold))
    return dups.round(2).to_dict(orient="records")


def render_tprm_duplicates(
    rows: Optional[List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    if not rows:
        return [], []
    return rows, _table_columns(rows)


def load_tprm_quality(n_clicks: Optional[int]) -> List[Dict[str, Any]]:
    config = get_tprm_settings()
    try:
        dataset = read_tprm_dataset(config)
    except Exception:
        return []
    issues = run_tprm_quality_report(dataset)
    return [
        {
            "check_name": i.check_name,
            "description": i.description,
            "affected_rows": i.affected_rows,
            "total_rows": i.total_rows,
            "affected_pct": f"{i.affected_fraction:.1%}",
            "examples": ", ".join(i.examples),
        }
        for i in issues
    ]


def render_tprm_quality(
    rows: Optional[List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    if not rows:
        return [], []
    return rows, _table_columns(rows)
