import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html


def entity_resolution_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Possible duplicate entities"),
                html.P(
                    "Fuzzy name matches for human review - never auto-merged. "
                    "A wrong merge can hide activity or wrongly conflate two parties.",
                    className="text-muted small",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Similarity threshold"),
                                dcc.Slider(
                                    id="duplicate-threshold-slider",
                                    min=70, max=100, step=1, value=90,
                                    marks={i: str(i) for i in range(70, 101, 10)},
                                ),
                            ],
                            width=12, md=8,
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Find duplicates", id="find-duplicates-button", color="secondary",
                            ),
                            width=12, md=4, className="mt-2 mt-md-4",
                        ),
                    ],
                    className="mb-3 g-2",
                ),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="duplicates-table",
                    page_size=10,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "4px", "fontSize": 13},
                    style_header={"fontWeight": "bold"},
                ),
            ]
        ),
        className="mt-3",
    )
