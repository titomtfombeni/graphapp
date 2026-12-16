"""Top-of-tab Executive KRI RAG scorecard section for the AML dashboard."""

from typing import List

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc
from dash.development.base_component import Component

from src.viz.callbacks.kri import load_aml_kri_store, render_kri_scorecard
from src.viz.components.kri_scorecard import kri_scorecard_card


class AMLKRISection:
    """Top-of-tab Executive KRI RAG scorecard for AML transaction analytics."""

    name = "aml_kri"

    def build_stores(self) -> List[Component]:
        return [dcc.Store(id="aml-kri-store")]

    def build_component(self) -> Component:
        return dbc.Row(
            dbc.Col(
                kri_scorecard_card(
                    prefix="aml",
                    title="AML Executive KRI Scorecard",
                    subtitle=(
                        "Formalised Leading & Diagnostic KRIs with RAG thresholds (GET /kri)"
                    ),
                ),
                width=12,
            ),
            className="g-3",
        )

    def register_callbacks(self, app: Dash) -> None:
        app.callback(
            Output("aml-kri-store", "data"),
            Input("aml-refresh-kri-btn", "n_clicks"),
        )(load_aml_kri_store)

        app.callback(
            Output("aml-kri-badges", "children"),
            Output("aml-kri-body", "children"),
            Input("aml-kri-store", "data"),
        )(render_kri_scorecard)


AML_KRI_SECTION = AMLKRISection()
