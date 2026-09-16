import dash_bootstrap_components as dbc
from dash import dash_table, html


def data_quality_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Data quality"),
                html.P(
                    "Checks over raw transactions - missing fields, non-positive "
                    "amounts, duplicate rows, malformed country codes, and "
                    "explicitly-invalid categories.",
                    className="text-muted small",
                ),
                dbc.Button(
                    "Run checks", id="run-data-quality-button", color="secondary", className="mb-3",
                ),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="data-quality-table",
                    page_size=10,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "4px", "fontSize": 13},
                    style_header={"fontWeight": "bold"},
                    style_data_conditional=[
                        {
                            "if": {"filter_query": "{affected_rows} > 0"},
                            "backgroundColor": "#FFF3CD",
                        }
                    ],
                ),
            ]
        ),
        className="mt-3",
    )
