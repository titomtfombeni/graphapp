import dash_bootstrap_components as dbc
from dash import html


def summary_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Graph summary"),
                html.Div(id="graph-summary-text", children="No graph loaded yet."),
            ]
        ),
        className="mt-3",
    )
