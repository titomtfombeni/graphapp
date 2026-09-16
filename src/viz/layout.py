import dash_bootstrap_components as dbc
from dash import dcc, html

from src.viz.components.centrality_table import centrality_table_card
from src.viz.components.controls import controls_card
from src.viz.components.corridors import corridor_card
from src.viz.components.entity_resolution import entity_resolution_card
from src.viz.components.network_graph import network_graph_card
from src.viz.components.risk_table import risk_table_card
from src.viz.components.summary import summary_card
from src.viz.components.temporal import temporal_card


def build_layout() -> dbc.Container:
    return dbc.Container(
        [
            dcc.Store(id="graph-store"),
            dcc.Store(id="timeline-store"),
            dcc.Store(id="pass-through-store"),
            dcc.Store(id="duplicates-store"),
            dcc.Store(id="corridors-store"),
            html.H2("Graph Analytics", className="my-3"),
            dbc.Row(
                [
                    dbc.Col(controls_card(), width=12, lg=3),
                    dbc.Col([network_graph_card(), summary_card()], width=12, lg=6),
                    dbc.Col([centrality_table_card(), risk_table_card()], width=12, lg=3),
                ],
                className="g-3",
            ),
            dbc.Row(dbc.Col(temporal_card(), width=12), className="g-3"),
            dbc.Row(dbc.Col(entity_resolution_card(), width=12), className="g-3"),
            dbc.Row(dbc.Col(corridor_card(), width=12), className="g-3"),
        ],
        fluid=True,
        className="pb-4",
    )
