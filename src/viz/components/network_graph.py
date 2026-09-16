import dash_bootstrap_components as dbc
from dash import dcc, html

from src.viz.figures import empty_figure


def network_graph_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Transaction network"),
                dcc.Graph(
                    id="network-graph",
                    figure=empty_figure('Click "Load graph" to begin'),
                    style={"height": "600px"},
                ),
            ]
        )
    )
