import dash_bootstrap_components as dbc
from dash import html

from src.viz.sections import SECTIONS


def build_layout() -> dbc.Container:
    stores = [store for section in SECTIONS for store in section.build_stores()]
    rows = [section.build_component() for section in SECTIONS]

    return dbc.Container(
        [*stores, html.H2("Graph Analytics", className="my-3"), *rows],
        fluid=True,
        className="pb-4",
    )
