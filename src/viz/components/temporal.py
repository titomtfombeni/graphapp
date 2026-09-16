import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html

from src.viz.figures import empty_figure

_WINDOW_OPTIONS = [
    {"label": "Daily", "value": "D"},
    {"label": "Weekly", "value": "W"},
    {"label": "Monthly", "value": "M"},
    {"label": "Quarterly", "value": "Q"},
]


def temporal_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Temporal activity"),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Dropdown(
                                id="window-dropdown", options=_WINDOW_OPTIONS,  # type: ignore[arg-type]
                                value="M", clearable=False,
                            ),
                            width=12, md=4,
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Load timeline", id="load-timeline-button", color="secondary"
                            ),
                            width=12, md=4, className="mt-2 mt-md-0",
                        ),
                    ],
                    className="mb-3 g-2",
                ),
                dcc.Graph(
                    id="timeline-graph",
                    figure=empty_figure('Click "Load timeline"'),
                    style={"height": "300px"},
                ),
                html.H6(
                    "Pass-through accounts (inflow ≈ outflow within a window)", className="mt-3",
                ),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="pass-through-table",
                    page_size=5,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "4px", "fontSize": 13},
                    style_header={"fontWeight": "bold"},
                ),
            ]
        ),
        className="mt-3",
    )
