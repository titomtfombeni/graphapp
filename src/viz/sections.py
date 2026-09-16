"""Sections: self-contained slices of the Dash UI.

A ``Section`` bundles what a slice of the page looks like (``build_component``),
what client-side state it owns (``build_stores``), and how its callbacks wire
up (``register_callbacks``). Adding a new analytics tab means writing one
``Section`` and adding it to ``SECTIONS`` below - ``layout.py`` and
``callbacks/__init__.py`` never need to change.

Structural typing (``Protocol``), not inheritance - a Section is any object
with these three methods, matching the same pattern already used for
``RiskSignal`` in ``src.models.risk_scoring``. Each concrete Section composes
the pure ``src.viz.components`` builders and the thin ``src.viz.callbacks``
functions; it introduces no new component or callback logic of its own, and
holds no per-request state (safe under Dash's multi-user, stateless-per-
request model).
"""

from typing import List, Protocol

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, dcc
from dash.development.base_component import Component

from src.viz.callbacks.corridors import load_corridors, render_corridor_sankey
from src.viz.callbacks.data_quality import load_data_quality_report, render_data_quality_table
from src.viz.callbacks.entities import load_duplicates, render_duplicates_table
from src.viz.callbacks.graph import (
    load_graph,
    render_centrality_table,
    render_network_figure,
    render_risk_table,
    render_summary,
)
from src.viz.callbacks.temporal import (
    load_timeline,
    render_pass_through_table,
    render_timeline_figure,
)
from src.viz.components.centrality_table import centrality_table_card
from src.viz.components.controls import controls_card
from src.viz.components.corridors import corridor_card
from src.viz.components.data_quality import data_quality_card
from src.viz.components.entity_resolution import entity_resolution_card
from src.viz.components.network_graph import network_graph_card
from src.viz.components.risk_table import risk_table_card
from src.viz.components.summary import summary_card
from src.viz.components.temporal import temporal_card


class Section(Protocol):
    name: str

    def build_stores(self) -> List[Component]: ...
    def build_component(self) -> Component: ...
    def register_callbacks(self, app: Dash) -> None: ...


class MainGraphSection:
    """Controls, the network graph, and its centrality/risk tables."""

    name = "main_graph"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="graph-store")]

    def build_component(self) -> Component:
        # dcc.Loading shows a spinner over its children for as long as any
        # callback targeting one of their outputs is running - without it,
        # a multi-second graph/centrality/risk computation looks identical
        # to a frozen page.
        return dbc.Row(
            [
                dbc.Col(controls_card(), width=12, lg=3),
                dbc.Col(
                    dcc.Loading([network_graph_card(), summary_card()], type="circle"),
                    width=12, lg=6,
                ),
                dbc.Col(
                    dcc.Loading([centrality_table_card(), risk_table_card()], type="circle"),
                    width=12, lg=3,
                ),
            ],
            className="g-3",
        )

    def register_callbacks(self, app: Dash) -> None:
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


class TemporalSection:
    """Time-windowed activity: node/edge timeline and pass-through table."""

    name = "temporal"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="timeline-store"), dcc.Store(id="pass-through-store")]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(temporal_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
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


class EntityResolutionSection:
    """Fuzzy-matched duplicate-name candidates, for human review."""

    name = "entities"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="duplicates-store")]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(entity_resolution_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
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


class CorridorSection:
    """Jurisdiction (or other region) flow Sankey diagram."""

    name = "corridors"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="corridors-store")]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(corridor_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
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


class DataQualitySection:
    """Raw-data quality checks: missing fields, non-positive amounts,
    duplicate rows, malformed country codes, invalid categories."""

    name = "data_quality"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="data-quality-store")]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(data_quality_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("data-quality-store", "data"),
            Input("run-data-quality-button", "n_clicks"),
            prevent_initial_call=True,
        )(load_data_quality_report)

        app.callback(
            Output("data-quality-table", "data"),
            Output("data-quality-table", "columns"),
            Input("data-quality-store", "data"),
        )(render_data_quality_table)


SECTIONS: List[Section] = [
    MainGraphSection(),
    TemporalSection(),
    EntityResolutionSection(),
    CorridorSection(),
    DataQualitySection(),
]


def register_callbacks(app: Dash) -> None:
    for section in SECTIONS:
        section.register_callbacks(app)
