"""Thin callbacks for the main network graph: load, colour, and table views.

No analysis logic lives here - only reshaping between what ``src`` returns
and what the Dash components need.
"""

from typing import Any, Dict, List, Optional, Tuple

import dash

from src.config import DBPaths, ModelParams
from src.graphs.centrality import centrality_table
from src.graphs.community import detect_communities
from src.graphs.loading import GraphNotBuiltError, load_graph_from_store
from src.graphs.styling import colour_scale_by_value, graph_layout, nodes_above_threshold
from src.graphs.temporal import pass_through_history
from src.ingestion import sqlite_store
from src.models.risk_scoring import RiskContext, compute_risk_scores
from src.pipeline import GraphPipeline
from src.transforms.temporal import split_into_windows
from src.viz.callbacks.shared import get_settings
from src.viz.figures import build_network_figure, empty_figure

DEFAULT_RISK_WINDOW = "M"


def load_graph(run_clicks: Optional[int], load_clicks: Optional[int]) -> Tuple[Optional[dict], str]:
    """Optionally (re)run the pipeline, then load the graph into a JSON-safe dict."""
    db_paths, model_params = get_settings()

    if dash.ctx.triggered_id == "run-pipeline-button":
        GraphPipeline(db_paths, model_params).run()

    try:
        graph = load_graph_from_store(db_paths, model_params)
    except GraphNotBuiltError as exc:
        return None, str(exc)

    # Spectral is O(V) and near-instant; spring's force simulation is O(V^2)
    # per iteration and takes tens of seconds past a couple thousand nodes.
    positions = graph_layout(graph, layout="spectral")
    degrees = dict(graph.degree())
    centrality = centrality_table(graph, extended=True)
    communities = detect_communities(graph)
    risk_table = _risk_scores(db_paths, model_params, centrality)

    data = {
        "nodes": list(graph.nodes),
        "edges": [list(edge) for edge in graph.edges],
        "positions": {node: list(pos) for node, pos in positions.items()},
        "degrees": degrees,
        "communities": communities,
        "centrality": centrality.to_dict(orient="records"),
        "risk": dict(zip(risk_table["account"], risk_table["risk_score"], strict=True)),
        "risk_table": risk_table.to_dict(orient="records"),
    }
    status = (
        f"Loaded {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges, "
        f"{len(set(communities.values()))} communities."
    )
    return data, status


def _risk_scores(db_paths: DBPaths, model_params: ModelParams, centrality):
    """Risk scores using the default monthly pass-through window; the
    dedicated /risk/scores API exposes tunable windows/weights."""
    node_table = sqlite_store.read_table(
        db_paths.db_url, db_paths.node_data_table, db_paths.max_rows
    )
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    windows = split_into_windows(raw_data, model_params.date_field, DEFAULT_RISK_WINDOW)
    history = pass_through_history(windows, model_params)
    context = RiskContext(
        centrality_table=centrality,
        node_table=node_table,
        pass_through_history=history,
        nodes_col=model_params.nodes_col,
        source=model_params.source,
        target=model_params.target,
        raw_data=raw_data,
        date_field=model_params.date_field,
    )
    return compute_risk_scores(context)


def render_network_figure(data: Optional[dict], threshold: int, colour_type: str, colour_by: str):
    if not data:
        return empty_figure('Click "Load graph" to begin')

    degrees: Dict[str, int] = data["degrees"]
    visible = nodes_above_threshold(degrees, threshold)
    positions = {node: tuple(pos) for node, pos in data["positions"].items()}

    colour_values = {"community": data["communities"], "risk": data["risk"]}.get(colour_by, degrees)
    node_colours = colour_scale_by_value(colour_values, colour_type)
    node_sizes = {node: degree**0.5 * 6 for node, degree in degrees.items()}
    hover_text = {
        node: (
            f"{node} (degree {degrees[node]}, community {data['communities'][node]}, "
            f"risk {data['risk'].get(node, 0.0):.2f})"
        )
        for node in data["nodes"]
    }

    nodes = [n for n in data["nodes"] if n in visible]
    edges = [tuple(e) for e in data["edges"] if e[0] in visible and e[1] in visible]

    return build_network_figure(nodes, edges, positions, node_sizes, node_colours, hover_text)


def render_centrality_table(
    data: Optional[dict], extended: bool
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    if not data:
        return [], []

    basic_cols = ["NodeNames", "Degree_Centrality_Nbrs"]
    extended_cols = ["Degree_Centrality", "Betweenness_Centrality", "PageRank"]
    columns = basic_cols + (extended_cols if extended else [])

    rows = [{col: record.get(col) for col in columns} for record in data["centrality"]]
    return rows, [{"name": col, "id": col} for col in columns]


def render_summary(data: Optional[dict]) -> str:
    if not data:
        return "No graph loaded yet."
    community_count = len(set(data["communities"].values()))
    return f"{len(data['nodes'])} nodes, {len(data['edges'])} edges, {community_count} communities."


def render_risk_table(
    data: Optional[dict],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    columns = [
        "account", "risk_score", "betweenness_score", "pagerank_score",
        "pass_through_score", "fan_out_score", "lifespan_burst_score",
    ]
    if not data:
        return [], [{"name": col, "id": col} for col in columns]

    rows = [{col: record.get(col) for col in columns} for record in data["risk_table"]]
    return rows, [{"name": col, "id": col} for col in columns]
