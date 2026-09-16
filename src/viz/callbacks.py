"""Thin Dash callbacks: parse inputs, call src.graphs/src.pipeline, format output.

No analysis logic lives here - only reshaping between what ``src`` returns
and what the Dash components need.
"""

from typing import Any, Dict, List, Optional, Tuple

import dash
from dash import Dash, Input, Output

from src.config import DBPaths, ModelParams
from src.graphs.centrality import centrality_table
from src.graphs.loading import GraphNotBuiltError, load_graph_from_store
from src.graphs.styling import colour_scale_by_value, graph_layout, nodes_above_threshold
from src.pipeline import GraphPipeline
from src.viz.figures import build_network_figure, empty_figure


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

    data = {
        "nodes": list(graph.nodes),
        "edges": [list(edge) for edge in graph.edges],
        "positions": {node: list(pos) for node, pos in positions.items()},
        "degrees": degrees,
        "centrality": centrality.to_dict(orient="records"),
    }
    status = f"Loaded {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges."
    return data, status


def render_network_figure(data: Optional[dict], threshold: int, colour_type: str):
    if not data:
        return empty_figure('Click "Load graph" to begin')

    degrees: Dict[str, int] = data["degrees"]
    visible = nodes_above_threshold(degrees, threshold)
    positions = {node: tuple(pos) for node, pos in data["positions"].items()}
    node_colours = colour_scale_by_value(degrees, colour_type)
    node_sizes = {node: degree**0.5 * 6 for node, degree in degrees.items()}
    hover_text = {node: f"{node} (degree {degrees[node]})" for node in data["nodes"]}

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
    return f"{len(data['nodes'])} nodes, {len(data['edges'])} edges."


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
