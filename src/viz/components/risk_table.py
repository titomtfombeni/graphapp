import dash_bootstrap_components as dbc
from dash import dash_table, html


def risk_table_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Risk scores"),
                html.P(
                    "Rank-based composite of centrality and pass-through behaviour. "
                    "See /risk/scores for tunable weights.",
                    className="text-muted small",
                ),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="risk-table",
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
