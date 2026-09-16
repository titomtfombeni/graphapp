import dash_bootstrap_components as dbc
from dash import dcc, html

from src.viz.components.centrality_table import centrality_table_card
from src.viz.components.controls import controls_card
from src.viz.components.network_graph import network_graph_card
from src.viz.components.summary import summary_card


def build_layout() -> dbc.Container:
    return dbc.Container(
        [
            dcc.Store(id="graph-store"),
            html.H2("Graph Analytics", className="my-3"),
            dbc.Row(
                [
                    dbc.Col(controls_card(), width=12, lg=3),
                    dbc.Col([network_graph_card(), summary_card()], width=12, lg=6),
                    dbc.Col(centrality_table_card(), width=12, lg=3),
                ],
                className="g-3",
            ),
        ],
        fluid=True,
        className="pb-4",
    )
