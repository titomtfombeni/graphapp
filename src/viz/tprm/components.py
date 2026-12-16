"""Bootstrap card components for the TPRM dashboard tab."""

import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html

_TABLE_CELL_STYLE = {"textAlign": "left", "padding": "4px", "fontSize": 13}
_TABLE_HEADER_STYLE = {"fontWeight": "bold"}


def tprm_controls_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("TPRM Controls"),
                dbc.ButtonGroup(
                    [
                        dbc.Button(
                            "Run TPRM pipeline", id="tprm-run-pipeline-btn", color="primary"
                        ),
                        dbc.Button("Load TPRM graph", id="tprm-load-graph-btn", color="secondary"),
                    ],
                    className="mb-3",
                ),
                html.Div(id="tprm-pipeline-status", className="text-muted small mb-3"),
                html.Label("Colour nodes by"),
                dbc.RadioItems(
                    id="tprm-colour-by-radio",
                    options=[
                        {"label": "Entity type", "value": "node_type"},
                        {"label": "Risk score", "value": "risk"},
                        {"label": "Community", "value": "community"},
                        {"label": "Criticality", "value": "criticality"},
                    ],
                    value="risk",
                    inline=False,
                ),
                html.Label("Filter by vendor sector", className="mt-3"),
                dcc.Dropdown(
                    id="tprm-sector-filter",
                    options=[{"label": "All sectors", "value": "ALL"}],  # type: ignore[arg-type]
                    value="ALL",
                    clearable=False,
                ),
                html.Label("Min dependency degree", className="mt-3"),
                dcc.Slider(
                    id="tprm-min-degree-slider",
                    min=0,
                    max=10,
                    step=1,
                    value=1,
                    marks={i: str(i) for i in range(0, 11, 2)},
                ),
            ]
        )
    )


def tprm_network_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Vendor <-> Fourth-Party Dependency Network"),
                html.P(
                    "Circles are third-party vendors; diamonds are shared fourth-party "
                    "sub-providers sized by dependent vendor count.",
                    className="text-muted small",
                ),
                dcc.Graph(id="tprm-network-graph", style={"height": "540px"}),
            ]
        )
    )


def tprm_summary_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Portfolio Summary"),
                html.Div(id="tprm-summary-text", className="small"),
            ]
        ),
        className="mt-3",
    )


def tprm_risk_table_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Vendor Composite Risk Triage"),
                html.P(
                    "Explainable rank-based score across 6 signals (concentration, exposure, "
                    "incidents, SLA, payment distress, governance). See /tprm/risk/scores.",
                    className="text-muted small",
                ),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="tprm-risk-table",
                    page_size=12,
                    sort_action="native",
                    filter_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell=_TABLE_CELL_STYLE,
                    style_header=_TABLE_HEADER_STYLE,
                ),
            ]
        )
    )


def tprm_cascade_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Fourth-Party Blast Radius & Concentration Hubs"),
                html.P(
                    "If a single fourth party suffers an outage or breach, how many third-party "
                    "vendors and how much total exposure sit inside its blast radius?",
                    className="text-muted small",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(id="tprm-cascade-bar", style={"height": "380px"}),
                            width=12,
                            lg=6,
                        ),
                        dbc.Col(
                            dash_table.DataTable(  # type: ignore[attr-defined]
                                id="tprm-cascade-table",
                                page_size=10,
                                sort_action="native",
                                style_table={"overflowX": "auto"},
                                style_cell=_TABLE_CELL_STYLE,
                                style_header=_TABLE_HEADER_STYLE,
                            ),
                            width=12,
                            lg=6,
                        ),
                    ],
                    className="g-3",
                ),
                html.Hr(),
                html.H6("Concentration Clusters (Louvain Communities)"),
                dash_table.DataTable(  # type: ignore[attr-defined]
                    id="tprm-clusters-table",
                    page_size=8,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell=_TABLE_CELL_STYLE,
                    style_header=_TABLE_HEADER_STYLE,
                ),
            ]
        ),
        className="mt-3",
    )


def tprm_corridors_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Exposure Concentration Corridors (Sankey)"),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Dropdown(
                                id="tprm-corridor-slice-dropdown",
                                options=[  # type: ignore[arg-type]
                                    {
                                        "label": "Vendor Sector -> 4th-Party Type",
                                        "value": "sector_to_fp_type",
                                    },
                                    {
                                        "label": "Service Category -> 4th-Party",
                                        "value": "service_to_fp",
                                    },
                                    {
                                        "label": "Vendor Sector -> 4th-Party",
                                        "value": "sector_to_fp",
                                    },
                                    {
                                        "label": "Vendor Country -> 4th-Party Type",
                                        "value": "country_to_fp_type",
                                    },
                                ],
                                value="sector_to_fp_type",
                                clearable=False,
                            ),
                            width=12,
                            lg=4,
                        ),
                        dbc.Col(
                            dbc.RadioItems(
                                id="tprm-corridor-value-radio",
                                options=[
                                    {"label": "Total Exposure (ZAR)", "value": "total"},
                                    {"label": "Dependency Count", "value": "count"},
                                ],
                                value="total",
                                inline=True,
                            ),
                            width=12,
                            lg=4,
                            className="d-flex align-items-center",
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Load corridors",
                                id="tprm-load-corridors-btn",
                                color="secondary",
                            ),
                            width=12,
                            lg=4,
                        ),
                    ],
                    className="g-2 mb-3",
                ),
                dcc.Loading(
                    dcc.Graph(id="tprm-corridor-sankey", style={"height": "420px"}),
                    type="circle",
                ),
            ]
        ),
        className="mt-3",
    )


def tprm_temporal_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Temporal Risk Trends (Incidents, Lifecycle & Payment Distress)"),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Dropdown(
                                id="tprm-window-dropdown",
                                options=[  # type: ignore[arg-type]
                                    {"label": "Monthly (M)", "value": "M"},
                                    {"label": "Quarterly (Q)", "value": "Q"},
                                    {"label": "Yearly (Y)", "value": "Y"},
                                ],
                                value="Q",
                                clearable=False,
                            ),
                            width=12,
                            lg=3,
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Load temporal trends",
                                id="tprm-load-temporal-btn",
                                color="secondary",
                            ),
                            width=12,
                            lg=3,
                        ),
                    ],
                    className="g-2 mb-3",
                ),
                dcc.Loading(
                    dbc.Row(
                        [
                            dbc.Col(
                                dcc.Graph(id="tprm-incidents-graph", style={"height": "320px"}),
                                width=12,
                                lg=4,
                            ),
                            dbc.Col(
                                dcc.Graph(id="tprm-lifecycle-graph", style={"height": "320px"}),
                                width=12,
                                lg=4,
                            ),
                            dbc.Col(
                                dcc.Graph(id="tprm-payments-graph", style={"height": "320px"}),
                                width=12,
                                lg=4,
                            ),
                        ],
                        className="g-3",
                    ),
                    type="circle",
                ),
            ]
        ),
        className="mt-3",
    )


def tprm_data_integrity_card() -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H5("Vendor Entity Resolution & Data Quality"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H6("Duplicate / Near-Duplicate Vendor Names"),
                                html.Label("Similarity threshold"),
                                dcc.Slider(
                                    id="tprm-dup-threshold-slider",
                                    min=70,
                                    max=100,
                                    step=5,
                                    value=85,
                                    marks={i: str(i) for i in range(70, 101, 5)},
                                ),
                                dbc.Button(
                                    "Find duplicate vendors",
                                    id="tprm-find-duplicates-btn",
                                    color="secondary",
                                    className="my-2",
                                ),
                                dash_table.DataTable(  # type: ignore[attr-defined]
                                    id="tprm-duplicates-table",
                                    page_size=8,
                                    sort_action="native",
                                    style_table={"overflowX": "auto"},
                                    style_cell=_TABLE_CELL_STYLE,
                                    style_header=_TABLE_HEADER_STYLE,
                                ),
                            ],
                            width=12,
                            lg=6,
                        ),
                        dbc.Col(
                            [
                                html.H6("TPRM Data Quality & Governance Checks"),
                                dbc.Button(
                                    "Run TPRM quality checks",
                                    id="tprm-run-quality-btn",
                                    color="secondary",
                                    className="my-2",
                                ),
                                dash_table.DataTable(  # type: ignore[attr-defined]
                                    id="tprm-quality-table",
                                    page_size=10,
                                    sort_action="native",
                                    style_table={"overflowX": "auto"},
                                    style_cell=_TABLE_CELL_STYLE,
                                    style_header=_TABLE_HEADER_STYLE,
                                ),
                            ],
                            width=12,
                            lg=6,
                        ),
                    ],
                    className="g-3",
                ),
            ]
        ),
        className="mt-3",
    )
