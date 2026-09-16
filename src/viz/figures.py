"""Pure functions turning graph data into Plotly figures. No Dash here."""

from typing import Dict, List, Sequence, Tuple

import plotly.graph_objects as go

Position = Tuple[float, float]


def build_network_figure(
    nodes: Sequence[str],
    edges: Sequence[Tuple[str, str]],
    positions: Dict[str, Position],
    node_sizes: Dict[str, float],
    node_colours: Dict[str, str],
    hover_text: Dict[str, str],
) -> go.Figure:
    """A 2D node-link diagram: grey edge lines under a coloured/sized node scatter."""
    edge_x: List[float] = []
    edge_y: List[float] = []
    for src, tgt in edges:
        x0, y0 = positions[src]
        x1, y1 = positions[tgt]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=0.5, color="#B0B0B0"), hoverinfo="none",
    )

    node_trace = go.Scatter(
        x=[positions[n][0] for n in nodes],
        y=[positions[n][1] for n in nodes],
        mode="markers",
        marker=dict(
            size=[max(node_sizes.get(n, 1.0), 4.0) for n in nodes],
            color=[node_colours.get(n, "#5D69B1") for n in nodes],
            line=dict(width=0.5, color="#FFFFFF"),
        ),
        text=[hover_text.get(n, str(n)) for n in nodes],
        hoverinfo="text",
    )

    figure = go.Figure(data=[edge_trace, node_trace])
    figure.update_layout(
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white",
    )
    return figure


def empty_figure(message: str) -> go.Figure:
    """A placeholder figure with a centred message (e.g. before data loads)."""
    figure = go.Figure()
    figure.add_annotation(
        text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        font=dict(size=16, color="#888888"),
    )
    figure.update_layout(
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return figure
