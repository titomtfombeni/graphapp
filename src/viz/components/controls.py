import dash_bootstrap_components as dbc
from dash import dcc, html

from src.graphs.styling import available_colourmaps

_COLOURMAP_OPTIONS = [{"label": name, "value": name} for name in available_colourmaps()]


def controls_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Controls"),
                dbc.ButtonGroup(
                    [
                        dbc.Button("Run pipeline", id="run-pipeline-button", color="primary"),
                        dbc.Button("Load graph", id="load-graph-button", color="secondary"),
                    ],
                    className="mb-3",
                ),
                html.Div(id="pipeline-status", className="text-muted small mb-3"),
                html.Label("Degree threshold (hide nodes below)"),
                dcc.Slider(
                    id="degree-threshold-slider",
                    min=1, max=10, step=1, value=1,
                    marks={i: str(i) for i in range(1, 11)},
                ),
                html.Label("Colour nodes by", className="mt-4"),
                dbc.RadioItems(
                    id="colour-by-radio",
                    options=[
                        {"label": "Degree", "value": "degree"},
                        {"label": "Community", "value": "community"},
                        {"label": "Risk score", "value": "risk"},
                    ],
                    value="degree",
                    inline=True,
                ),
                html.Label("Colour map", className="mt-3"),
                dcc.Dropdown(
                    id="colourmap-dropdown",
                    options=_COLOURMAP_OPTIONS,  # type: ignore[arg-type]
                    value="viridis",
                    clearable=False,
                ),
                dbc.Switch(
                    id="extended-centrality-switch",
                    label="Extended centrality metrics",
                    value=False,
                    className="mt-4",
                ),
            ]
        )
    )
