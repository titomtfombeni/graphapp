"""Dash application entrypoint.

Run with: python -m src.viz.app
"""

import dash_bootstrap_components as dbc
from dash import Dash

from src.viz.callbacks import register_callbacks
from src.viz.layout import build_layout

app = Dash(__name__, external_stylesheets=[dbc.themes.MINTY])
app.title = "Graph Analytics"
app.layout = build_layout()
register_callbacks(app)

if __name__ == "__main__":
    app.run(debug=True)
