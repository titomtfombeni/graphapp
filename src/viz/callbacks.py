"""Thin Dash callbacks: parse inputs, call src.graphs/src.pipeline, format output.

No analysis logic lives here - only reshaping between what ``src`` returns
and what the Dash components need.
"""

from typing import Any, Dict, List, Optional, Tuple

import dash
from dash import Dash, Input, Output, State

from src.config import DBPaths, ModelParams
from src.graphs.centrality import centrality_table
from src.graphs.community import detect_communities
from src.graphs.loading import GraphNotBuiltError, load_graph_from_store
from src.graphs.styling import colour_scale_by_value, graph_layout, nodes_above_threshold
from src.graphs.temporal import (
    build_temporal_graphs,
    detect_pass_through_accounts,
    snapshot_summary_table,
)
from src.ingestion import sqlite_store
from src.pipeline import GraphPipeline
from src.transforms.temporal import split_into_windows
from src.viz.figures import build_network_figure, build_timeline_figure, empty_figure


def _settings() -> Tuple[DBPaths, ModelParams]:
    return DBPaths(), ModelParams()


def load_graph(run_clicks: Optional[int], load_clicks: Optional[int]) -> Tuple[Optional[dict], str]:
    """Optionally (re)run the pipeline, then load the graph into a JSON-safe dict."""
    db_paths, model_params = _settings()

    if dash.ctx.triggered_id == "run-pipeline-button":
        GraphPipeline(db_paths, model_params).run()

    try:
        graph = load_graph_from_store(db_paths, model_params)
    except GraphNotBuiltError as exc:
        return None, str(exc)

    positions = graph_layout(graph, layout="spring")
    degrees = dict(graph.degree())
    centrality = centrality_table(graph, extended=True)
    communities = detect_communities(graph)

    data = {
        "nodes": list(graph.nodes),
        "edges": [list(edge) for edge in graph.edges],
        "positions": {node: list(pos) for node, pos in positions.items()},
        "degrees": degrees,
        "communities": communities,
        "centrality": centrality.to_dict(orient="records"),
    }
    status = (
        f"Loaded {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges, "
        f"{len(set(communities.values()))} communities."
    )
    return data, status


def render_network_figure(data: Optional[dict], threshold: int, colour_type: str, colour_by: str):
    if not data:
        return empty_figure('Click "Load graph" to begin')

    degrees: Dict[str, int] = data["degrees"]
    visible = nodes_above_threshold(degrees, threshold)
    positions = {node: tuple(pos) for node, pos in data["positions"].items()}

    colour_values = data["communities"] if colour_by == "community" else degrees
    node_colours = colour_scale_by_value(colour_values, colour_type)
    node_sizes = {node: degree**0.5 * 6 for node, degree in degrees.items()}
    hover_text = {
        node: f"{node} (degree {degrees[node]}, community {data['communities'][node]})"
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
    extended_cols = [
        "Degree_Centrality", "Betweenness_Centrality", "Closeness_Centrality",
        "Load_Centrality", "PageRank",
    ]
    columns = basic_cols + (extended_cols if extended else [])

    rows = [{col: record.get(col) for col in columns} for record in data["centrality"]]
    return rows, [{"name": col, "id": col} for col in columns]


def render_summary(data: Optional[dict]) -> str:
    if not data:
        return "No graph loaded yet."
    community_count = len(set(data["communities"].values()))
    return f"{len(data['nodes'])} nodes, {len(data['edges'])} edges, {community_count} communities."


def load_timeline(n_clicks: Optional[int], window: str) -> Tuple[List[dict], List[dict]]:
    """Build one graph per time window and flag pass-through accounts in each."""
    db_paths, model_params = _settings()
    raw_data = sqlite_store.read_table(db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows)
    windows = split_into_windows(raw_data, model_params.date_field, window)

    graphs = build_temporal_graphs(windows, model_params)
    snapshot_rows = snapshot_summary_table(graphs).to_dict(orient="records")

    pass_through_rows: List[dict] = []
    for label, window_data in windows.items():
        flagged = detect_pass_through_accounts(window_data, model_params)
        flagged = flagged[flagged["is_pass_through"]].copy()
        flagged.insert(0, "window", label)
        pass_through_rows.extend(flagged.to_dict(orient="records"))

    return snapshot_rows, pass_through_rows


def render_timeline_figure(snapshot_rows: Optional[List[dict]]):
    if not snapshot_rows:
        return empty_figure('Click "Load timeline"')
    return build_timeline_figure(snapshot_rows)


def render_pass_through_table(
    pass_through_rows: Optional[List[dict]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    columns = ["window", "account", "inflow", "outflow", "pass_through_ratio"]
    if not pass_through_rows:
        return [], [{"name": col, "id": col} for col in columns]

    rows = [{col: record.get(col) for col in columns} for record in pass_through_rows]
    return rows, [{"name": col, "id": col} for col in columns]


def register_callbacks(app: Dash) -> None:
    app.callback(
        Output("graph-store", "data"),
        Output("pipeline-status", "children"),
        Input("run-pipeline-button", "n_clicks"),
        Input("load-graph-button", "n_clicks"),
        prevent_initial_call=True,
    )(load_graph)

    app.callback(
        Output("network-graph", "figure"),
        Input("graph-store", "data"),
        Input("degree-threshold-slider", "value"),
        Input("colourmap-dropdown", "value"),
        Input("colour-by-radio", "value"),
    )(render_network_figure)

    app.callback(
        Output("centrality-table", "data"),
        Output("centrality-table", "columns"),
        Input("graph-store", "data"),
        Input("extended-centrality-switch", "value"),
    )(render_centrality_table)

    app.callback(
        Output("graph-summary-text", "children"),
        Input("graph-store", "data"),
    )(render_summary)

    app.callback(
        Output("timeline-store", "data"),
        Output("pass-through-store", "data"),
        Input("load-timeline-button", "n_clicks"),
        State("window-dropdown", "value"),
        prevent_initial_call=True,
    )(load_timeline)

    app.callback(
        Output("timeline-graph", "figure"),
        Input("timeline-store", "data"),
    )(render_timeline_figure)

    app.callback(
        Output("pass-through-table", "data"),
        Output("pass-through-table", "columns"),
        Input("pass-through-store", "data"),
    )(render_pass_through_table)
