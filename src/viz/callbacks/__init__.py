"""Re-exports the individual callback functions (split across ``graph``,
``temporal``, ``entities``, ``corridors``, ``data_quality``) so they can be
imported and unit-tested directly, without needing a running Dash app or
callback context. Wiring them to component IDs happens per-Section in
``src.viz.sections`` - see ``register_callbacks`` there.
"""

from src.viz.callbacks.corridors import load_corridors, render_corridor_sankey
from src.viz.callbacks.data_quality import load_data_quality_report, render_data_quality_table
from src.viz.callbacks.entities import load_duplicates, render_duplicates_table
from src.viz.callbacks.graph import (
    load_graph,
    render_centrality_table,
    render_network_figure,
    render_risk_table,
    render_summary,
)
from src.viz.callbacks.temporal import (
    load_timeline,
    render_pass_through_table,
    render_timeline_figure,
)

__all__ = [
    "load_graph",
    "render_network_figure",
    "render_centrality_table",
    "render_summary",
    "render_risk_table",
    "load_timeline",
    "render_timeline_figure",
    "render_pass_through_table",
    "load_duplicates",
    "render_duplicates_table",
    "load_corridors",
    "render_corridor_sankey",
    "load_data_quality_report",
    "render_data_quality_table",
]
