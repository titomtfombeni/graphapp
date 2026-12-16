"""Self-contained Dash UI sections for the Third-Party Risk Management (TPRM) tab.

Implements the same ``Section`` protocol defined in ``src.viz.sections``.
"""

from typing import List

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, dcc
from dash.development.base_component import Component

from src.viz.callbacks.kri import load_tprm_kri_store, render_kri_scorecard
from src.viz.components.kri_scorecard import kri_scorecard_card
from src.viz.sections import Section
from src.viz.tprm.callbacks import (
    load_tprm_corridors,
    load_tprm_duplicates,
    load_tprm_graph,
    load_tprm_quality,
    load_tprm_temporal,
    render_tprm_cascade,
    render_tprm_corridor_sankey,
    render_tprm_duplicates,
    render_tprm_network,
    render_tprm_quality,
    render_tprm_risk_table,
    render_tprm_summary,
    render_tprm_temporal,
)
from src.viz.tprm.components import (
    tprm_cascade_card,
    tprm_controls_card,
    tprm_corridors_card,
    tprm_data_integrity_card,
    tprm_network_card,
    tprm_risk_table_card,
    tprm_summary_card,
    tprm_temporal_card,
)


class TPRMKRISection:
    """Top-of-tab Executive KRI RAG scorecard for Third-Party Risk Management."""

    name = "tprm_kri"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="tprm-kri-store")]

    def build_component(self) -> Component:
        return dbc.Row(
            dbc.Col(
                kri_scorecard_card(
                    prefix="tprm",
                    title="TPRM Executive KRI Scorecard",
                    subtitle=(
                        "Formalised Leading & Diagnostic KRIs with RAG thresholds "
                        "(GET /tprm/kri)"
                    ),
                ),
                width=12,
            ),
            className="g-3",
        )

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("tprm-kri-store", "data"),
            Input("tprm-refresh-kri-btn", "n_clicks"),
        )(load_tprm_kri_store)

        app.callback(
            Output("tprm-kri-badges", "children"),
            Output("tprm-kri-body", "children"),
            Input("tprm-kri-store", "data"),
        )(render_kri_scorecard)


class TPRMMainSection:
    """TPRM controls, Vendor <-> Fourth-Party dependency graph, summary, and risk triage."""

    name = "tprm_main"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="tprm-graph-store")]

    def build_component(self) -> Component:
        return dbc.Row(
            [
                dbc.Col(tprm_controls_card(), width=12, lg=3),
                dbc.Col(
                    dcc.Loading([tprm_network_card(), tprm_summary_card()], type="circle"),
                    width=12,
                    lg=5,
                ),
                dbc.Col(
                    dcc.Loading(tprm_risk_table_card(), type="circle"),
                    width=12,
                    lg=4,
                ),
            ],
            className="g-3 mt-1",
        )

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("tprm-graph-store", "data"),
            Output("tprm-pipeline-status", "children"),
            Output("tprm-sector-filter", "options"),
            Input("tprm-run-pipeline-btn", "n_clicks"),
            Input("tprm-load-graph-btn", "n_clicks"),
            prevent_initial_call=True,
        )(load_tprm_graph)

        app.callback(
            Output("tprm-network-graph", "figure"),
            Input("tprm-graph-store", "data"),
            Input("tprm-colour-by-radio", "value"),
            Input("tprm-sector-filter", "value"),
            Input("tprm-min-degree-slider", "value"),
        )(render_tprm_network)

        app.callback(
            Output("tprm-summary-text", "children"),
            Input("tprm-graph-store", "data"),
        )(render_tprm_summary)

        app.callback(
            Output("tprm-risk-table", "data"),
            Output("tprm-risk-table", "columns"),
            Input("tprm-graph-store", "data"),
        )(render_tprm_risk_table)


class TPRMCascadeSection:
    """Fourth-party blast-radius chart/table and Louvain concentration clusters."""

    name = "tprm_cascade"

    def build_stores(self) -> List[Component]:
        return []

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(tprm_cascade_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("tprm-cascade-bar", "figure"),
            Output("tprm-cascade-table", "data"),
            Output("tprm-cascade-table", "columns"),
            Output("tprm-clusters-table", "data"),
            Output("tprm-clusters-table", "columns"),
            Input("tprm-graph-store", "data"),
        )(render_tprm_cascade)


class TPRMCorridorSection:
    """Exposure concentration Sankey across vendor attributes and fourth parties."""

    name = "tprm_corridors"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="tprm-corridors-store")]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(tprm_corridors_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("tprm-corridors-store", "data"),
            Input("tprm-load-corridors-btn", "n_clicks"),
            State("tprm-corridor-slice-dropdown", "value"),
            prevent_initial_call=True,
        )(load_tprm_corridors)

        app.callback(
            Output("tprm-corridor-sankey", "figure"),
            Input("tprm-corridors-store", "data"),
            Input("tprm-corridor-value-radio", "value"),
        )(render_tprm_corridor_sankey)


class TPRMTemporalSection:
    """Windowed risk incidents, vendor lifecycle deterioration, and payment distress."""

    name = "tprm_temporal"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="tprm-temporal-store")]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(tprm_temporal_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("tprm-temporal-store", "data"),
            Input("tprm-load-temporal-btn", "n_clicks"),
            State("tprm-window-dropdown", "value"),
            prevent_initial_call=True,
        )(load_tprm_temporal)

        app.callback(
            Output("tprm-incidents-graph", "figure"),
            Output("tprm-lifecycle-graph", "figure"),
            Output("tprm-payments-graph", "figure"),
            Input("tprm-temporal-store", "data"),
        )(render_tprm_temporal)


class TPRMDataIntegritySection:
    """Duplicate vendor legal-name review and TPRM data-quality checks."""

    name = "tprm_integrity"

    def build_stores(self) -> List[Component]:
        return [
            dcc.Store(id="tprm-duplicates-store"),
            dcc.Store(id="tprm-quality-store"),
        ]

    def build_component(self) -> Component:
        return dbc.Row(dbc.Col(tprm_data_integrity_card(), width=12), className="g-3")

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("tprm-duplicates-store", "data"),
            Input("tprm-find-duplicates-btn", "n_clicks"),
            State("tprm-dup-threshold-slider", "value"),
            prevent_initial_call=True,
        )(load_tprm_duplicates)

        app.callback(
            Output("tprm-duplicates-table", "data"),
            Output("tprm-duplicates-table", "columns"),
            Input("tprm-duplicates-store", "data"),
        )(render_tprm_duplicates)

        app.callback(
            Output("tprm-quality-store", "data"),
            Input("tprm-run-quality-btn", "n_clicks"),
            prevent_initial_call=True,
        )(load_tprm_quality)

        app.callback(
            Output("tprm-quality-table", "data"),
            Output("tprm-quality-table", "columns"),
            Input("tprm-quality-store", "data"),
        )(render_tprm_quality)


TPRM_SECTIONS: List[Section] = [
    TPRMKRISection(),
    TPRMMainSection(),
    TPRMCascadeSection(),
    TPRMCorridorSection(),
    TPRMTemporalSection(),
    TPRMDataIntegritySection(),
]


def register_tprm_callbacks(app: Dash) -> None:
    for section in TPRM_SECTIONS:
        section.register_callbacks(app)
