"""Pure Plotly figure builders for Third-Party Risk Management (TPRM)."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import plotly.graph_objects as go

from src.viz.figures import empty_figure

Position = Tuple[float, float]


def build_tprm_network_figure(
    nodes: Sequence[Dict[str, Any]],
    edges: Sequence[Tuple[str, str]],
    positions: Dict[str, Position],
    node_colours: Dict[str, str],
) -> go.Figure:
    """Bipartite Vendor <-> Fourth-Party dependency network figure.

    Fourth parties render as larger diamonds and third-party vendors as circles
    so sub-tier concentration hubs stand out immediately.
    """
    if not nodes:
        return empty_figure("No TPRM nodes match the active filter")

    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    for src, tgt in edges:
        if src in positions and tgt in positions:
            x0, y0 = positions[src]
            x1, y1 = positions[tgt]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=0.5, color="#C8C8C8"),
        hoverinfo="none",
        showlegend=False,
    )

    vendors = [n for n in nodes if n["node_type"] == "vendor"]
    fourth_parties = [n for n in nodes if n["node_type"] == "fourth_party"]

    def _trace(items: List[Dict[str, Any]], name: str, symbol: str, base_size: float) -> go.Scatter:
        return go.Scatter(
            x=[positions[n["node_id"]][0] for n in items],
            y=[positions[n["node_id"]][1] for n in items],
            mode="markers",
            name=name,
            marker=dict(
                symbol=symbol,
                size=[max(base_size + n["degree"] * 0.45, base_size) for n in items],
                color=[node_colours.get(n["node_id"], "#5D69B1") for n in items],
                line=dict(width=0.8, color="#FFFFFF"),
            ),
            text=[n["hover"] for n in items],
            hoverinfo="text",
        )

    traces: List[go.Scatter] = [edge_trace]
    if vendors:
        traces.append(_trace(vendors, "Third-Party Vendors", "circle", 8.0))
    if fourth_parties:
        traces.append(_trace(fourth_parties, "Fourth-Party Sub-Providers", "diamond", 14.0))

    figure = go.Figure(data=traces)
    figure.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white",
    )
    return figure


def build_cascade_bar_figure(
    cascade_rows: Sequence[Dict[str, Any]], top_n: int = 12
) -> go.Figure:
    """Horizontal bar chart ranking fourth parties by blast-radius exposure."""
    if not cascade_rows:
        return empty_figure("Load TPRM graph to view fourth-party blast radius")

    top = list(cascade_rows)[:top_n][::-1]
    names = [str(r["legal_name"]) for r in top]
    exposures = [float(r["blast_radius_exposure"]) / 1e6 for r in top]
    hover = [
        (
            f"{r['legal_name']} ({r['type']}, {r['criticality']})<br>"
            f"Dependent vendors: {r['dependent_vendor_count']} "
            f"({r['dependent_vendor_pct']:.1%})<br>"
            f"High-criticality vendors: {r['critical_vendor_count']}<br>"
            f"Blast-radius exposure: R{r['blast_radius_exposure']:,.0f}<br>"
            f"Blast-radius expected loss: R{r['blast_radius_expected_loss']:,.0f}"
        )
        for r in top
    ]

    figure = go.Figure(
        go.Bar(
            x=exposures,
            y=names,
            orientation="h",
            marker_color="#2C7BB6",
            text=[f"{r['dependent_vendor_count']} vendors" for r in top],
            textposition="auto",
            hovertext=hover,
            hoverinfo="text",
        )
    )
    figure.update_layout(
        xaxis_title="Blast-Radius Exposure (ZAR Millions)",
        margin=dict(l=10, r=10, t=20, b=30),
        plot_bgcolor="white",
    )
    return figure


def build_tprm_incidents_figure(incident_rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Incident count and financial impact over time."""
    if not incident_rows:
        return empty_figure("Load temporal trends to view risk incidents")

    windows = [str(r["window"]) for r in incident_rows]
    counts = [int(r["event_count"]) for r in incident_rows]
    impacts = [float(r["total_impact_zar"]) / 1e6 for r in incident_rows]

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=windows,
            y=impacts,
            name="Total Impact (ZAR M)",
            marker_color="#D95F02",
            opacity=0.7,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=windows,
            y=counts,
            name="Incident Count",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#1B9E77", width=2),
        )
    )
    figure.update_layout(
        margin=dict(l=10, r=10, t=30, b=20),
        legend=dict(orientation="h"),
        xaxis_title="Time Window",
        yaxis=dict(title="Impact (ZAR M)"),
        yaxis2=dict(title="Incidents", overlaying="y", side="right"),
        plot_bgcolor="white",
    )
    return figure


def build_tprm_lifecycle_figure(lifecycle_rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Stacked bar chart of vendor lifecycle states across time windows."""
    if not lifecycle_rows:
        return empty_figure("Load temporal trends to view lifecycle transitions")

    windows = [str(r["window"]) for r in lifecycle_rows]
    colours = {
        "Stable": "#2CA02C",
        "Monitored": "#FFBF00",
        "Stressed": "#FF7F0E",
        "Terminal": "#D62728",
    }
    figure = go.Figure()
    for state, colour in colours.items():
        figure.add_trace(
            go.Bar(
                x=windows,
                y=[int(r.get(state, 0)) for r in lifecycle_rows],
                name=state,
                marker_color=colour,
            )
        )
    figure.update_layout(
        barmode="stack",
        margin=dict(l=10, r=10, t=30, b=20),
        legend=dict(orientation="h"),
        xaxis_title="Time Window",
        yaxis_title="Unique Vendors",
        plot_bgcolor="white",
    )
    return figure


def build_tprm_payments_figure(payment_rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Overdue and disputed invoice rates over time."""
    if not payment_rows:
        return empty_figure("Load temporal trends to view payment distress")

    windows = [str(r["window"]) for r in payment_rows]
    overdue = [float(r["overdue_rate"]) * 100.0 for r in payment_rows]
    disputed = [float(r["disputed_rate"]) * 100.0 for r in payment_rows]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=windows,
            y=overdue,
            mode="lines+markers",
            name="Overdue (%)",
            line=dict(color="#E67E22"),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=windows,
            y=disputed,
            mode="lines+markers",
            name="Disputed (%)",
            line=dict(color="#C0392B"),
        )
    )
    figure.update_layout(
        margin=dict(l=10, r=10, t=30, b=20),
        legend=dict(orientation="h"),
        xaxis_title="Time Window",
        yaxis_title="Share of Transactions (%)",
        plot_bgcolor="white",
    )
    return figure
