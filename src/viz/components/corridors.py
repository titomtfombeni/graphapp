import dash_bootstrap_components as dbc
from dash import dcc, html

from src.viz.figures import empty_figure


def corridor_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Jurisdiction corridors"),
                html.P(
                    "Source -> target region flow, from raw transactions - "
                    "works even before the pipeline has run.",
                    className="text-muted small",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.RadioItems(
                                id="corridor-value-radio",
                                options=[  # type: ignore[arg-type]
                                    {"label": "Total amount", "value": "total"},
                                    {"label": "Transaction count", "value": "count"},
                                ],
                                value="total",
                                inline=True,
                            ),
                            width=12, md=8,
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Load corridors", id="load-corridors-button", color="secondary"
                            ),
                            width=12, md=4, className="mt-2 mt-md-0",
                        ),
                    ],
                    className="mb-3 g-2",
                ),
                dcc.Graph(
                    id="corridor-sankey",
                    figure=empty_figure('Click "Load corridors"'),
                    style={"height": "500px"},
                ),
            ]
        ),
        className="mt-3",
    )
