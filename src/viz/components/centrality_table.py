import dash_bootstrap_components as dbc
from dash import dash_table, html


def centrality_table_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Centrality"),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="centrality-table",
                    page_size=10,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "4px", "fontSize": 13},
                    style_header={"fontWeight": "bold"},
                ),
            ]
        )
    )
