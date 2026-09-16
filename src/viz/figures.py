"""Pure functions turning graph data into Plotly figures. No Dash here."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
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
    # None between each pair breaks the line so consecutive edges don't
    # visually connect to each other within the single Scatter trace.
    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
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


def build_timeline_figure(snapshots: Sequence[Dict[str, Any]]) -> go.Figure:
    """A line chart of node/edge counts across time windows."""
    windows = [row["window"] for row in snapshots]

    node_counts = [row["node_count"] for row in snapshots]
    edge_counts = [row["edge_count"] for row in snapshots]

    figure = go.Figure()
    figure.add_trace(go.Scatter(x=windows, y=node_counts, mode="lines+markers", name="Nodes"))
    figure.add_trace(go.Scatter(x=windows, y=edge_counts, mode="lines+markers", name="Edges"))
    figure.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h"),
        xaxis_title="Time window",
        yaxis_title="Count",
    )
    return figure


def build_corridor_sankey_figure(
    corridors: pd.DataFrame, value_field: str = "total", top_n: int = 15
) -> go.Figure:
    """A source-region -> target-region flow diagram.

    Source and target nodes stay distinct even for the same region (e.g.
    "GB (source)" / "GB (target)") - a Sankey link can't loop a node back
    to itself, and a self-corridor (GB -> GB) is common and legitimate here.
    Corridors beyond ``top_n`` (ranked by ``value_field``) are combined into
    a single "Other" flow so the diagram stays legible.
    """
    if corridors.empty:
        return empty_figure("No corridor data")

    top = corridors.nlargest(top_n, value_field)
    rows = top.to_dict(orient="records")

    remainder_value = corridors.drop(top.index)[value_field].sum()
    if remainder_value > 0:
        rows.append(
            {"source_region": "Other", "target_region": "Other", value_field: remainder_value}
        )

    source_labels = [f"{row['source_region']} (source)" for row in rows]
    target_labels = [f"{row['target_region']} (target)" for row in rows]
    all_labels = list(dict.fromkeys(source_labels + target_labels))
    label_index = {label: i for i, label in enumerate(all_labels)}

    figure = go.Figure(
        go.Sankey(
            node=dict(label=all_labels, pad=15, thickness=15),
            link=dict(
                source=[label_index[label] for label in source_labels],
                target=[label_index[label] for label in target_labels],
                value=[row[value_field] for row in rows],
            ),
        )
    )
    figure.update_layout(margin=dict(l=10, r=10, t=30, b=10))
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
