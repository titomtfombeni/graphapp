"""Dash application entrypoint.

Run with: python -m src.viz.app
"""

import dash_bootstrap_components as dbc
from dash import Dash

from src.logging_config import configure_logging
from src.viz.kri_section import AML_KRI_SECTION
from src.viz.layout import build_layout
from src.viz.sections import register_callbacks
from src.viz.tprm.sections import register_tprm_callbacks

configure_logging()

app = Dash(__name__, external_stylesheets=[dbc.themes.MINTY])
app.title = "Graph Analytics"
app.layout = build_layout()
register_callbacks(app)
AML_KRI_SECTION.register_callbacks(app)
register_tprm_callbacks(app)

if __name__ == "__main__":
    app.run(debug=True)
