"""Dash callback registration.

Split into ``graph`` (main network view: load, colour, centrality, risk),
``temporal`` (time-windowed activity: timeline, pass-through), ``entities``
(duplicate-name review), and ``corridors`` (jurisdiction-flow Sankey) - each
stays a single-responsibility module; this file only wires them to
component IDs.
"""

from dash import Dash, Input, Output, State

from src.viz.callbacks.corridors import load_corridors, render_corridor_sankey
from src.viz.callbacks.entities import load_duplicates, render_duplicates_table
from src.viz.callbacks.graph import (
    load_graph,
    render_centrality_table,
    render_network_figure,
    render_risk_table,
    render_summary,
)
from src.viz.callbacks.temporal import load_timeline, render_pass_through_table, render_timeline_figure

__all__ = [
    "load_graph",
    "render_network_figure",
    "render_centrality_table",
    "render_summary",
    "render_risk_table",
    "load_timeline",
    "render_timeline_figure",
    "render_pass_through_table",
    "load_duplicates",
    "render_duplicates_table",
    "load_corridors",
    "render_corridor_sankey",
    "register_callbacks",
]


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
        Output("risk-table", "data"),
        Output("risk-table", "columns"),
        Input("graph-store", "data"),
    )(render_risk_table)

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

    app.callback(
        Output("duplicates-store", "data"),
        Input("find-duplicates-button", "n_clicks"),
        State("duplicate-threshold-slider", "value"),
        prevent_initial_call=True,
    )(load_duplicates)

    app.callback(
        Output("duplicates-table", "data"),
        Output("duplicates-table", "columns"),
        Input("duplicates-store", "data"),
    )(render_duplicates_table)

    app.callback(
        Output("corridors-store", "data"),
        Input("load-corridors-button", "n_clicks"),
        prevent_initial_call=True,
    )(load_corridors)

    app.callback(
        Output("corridor-sankey", "figure"),
        Input("corridors-store", "data"),
        Input("corridor-value-radio", "value"),
    )(render_corridor_sankey)
