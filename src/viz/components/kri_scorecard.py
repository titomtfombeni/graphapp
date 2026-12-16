"""Reusable Executive Key Risk Indicator (KRI) RAG scorecard components."""

from typing import Any, Dict, List, Sequence, Tuple

import dash_bootstrap_components as dbc
from dash import dcc, html

_RAG_COLOURS = {
    "RED": ("danger", "#D9534F"),
    "AMBER": ("warning", "#F0AD4E"),
    "GREEN": ("success", "#2E7D32"),
}


def kri_scorecard_card(prefix: str, title: str, subtitle: str) -> dbc.Card:
    """Top-of-tab executive KRI scorecard shell with Refresh button and RAG summary pills."""
    return dbc.Card(
        dbc.CardBody(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H5(title, className="mb-0"),
                                html.Div(subtitle, className="text-muted small"),
                            ],
                            width=12,
                            lg=6,
                        ),
                        dbc.Col(
                            html.Div(
                                id=f"{prefix}-kri-badges",
                                className="d-flex gap-2 justify-content-lg-end align-items-center",
                            ),
                            width=12,
                            lg=4,
                            className="mt-2 mt-lg-0",
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Refresh KRIs",
                                id=f"{prefix}-refresh-kri-btn",
                                color="outline-primary",
                                size="sm",
                                className="w-100",
                            ),
                            width=12,
                            lg=2,
                            className="mt-2 mt-lg-0",
                        ),
                    ],
                    className="align-items-center mb-3",
                ),
                dcc.Loading(html.Div(id=f"{prefix}-kri-body"), type="circle"),
            ]
        ),
        className="mb-3 shadow-sm",
    )


def _single_kri_tile(item: Dict[str, Any]) -> dbc.Col:
    rag = str(item.get("rag_status", "GREEN"))
    badge_colour, border_hex = _RAG_COLOURS.get(rag, ("secondary", "#888888"))
    drivers = item.get("top_drivers") or []
    driver_text = ", ".join(drivers[:2]) if drivers else "No flagged drivers"

    return dbc.Col(
        dbc.Card(
            dbc.CardBody(
                [
                    html.Div(
                        [
                            html.Span(
                                item["name"],
                                className="fw-semibold small",
                                style={"lineHeight": "1.2"},
                            ),
                            dbc.Badge(rag, color=badge_colour, className="ms-1"),
                        ],
                        className="d-flex justify-content-between align-items-start mb-1",
                    ),
                    html.Div(
                        item["formatted_value"],
                        className="fs-4 fw-bold my-1",
                        style={"color": border_hex},
                    ),
                    html.Div(
                        item["formatted_thresholds"],
                        className="text-muted",
                        style={"fontSize": "11px"},
                    ),
                    html.Div(
                        f"Owner: {item['owner']}",
                        className="text-muted mt-1",
                        style={"fontSize": "11px"},
                    ),
                    html.Div(
                        f"Drivers: {driver_text}",
                        className="text-truncate mt-1",
                        style={"fontSize": "11px"},
                        title=", ".join(drivers),
                    ),
                ],
                className="p-2",
            ),
            style={"borderLeft": f"4px solid {border_hex}", "height": "100%"},
            className="bg-light",
        ),
        xs=12,
        sm=6,
        lg=True,
        className="mb-2",
    )


def render_kri_scorecard_body(
    items: Sequence[Dict[str, Any]],
) -> Tuple[List[Any], Any]:
    """Render RAG summary pills and Leading / Diagnostic KRI rows from serialized KRI dicts."""
    if not items:
        return (
            [dbc.Badge("Not loaded", color="secondary")],
            html.Div(
                "No KRI data available yet. Ensure the pipeline has been run, then click Refresh.",
                className="text-muted small",
            ),
        )

    counts = {"RED": 0, "AMBER": 0, "GREEN": 0}
    for item in items:
        rag = str(item.get("rag_status", "GREEN"))
        counts[rag] = counts.get(rag, 0) + 1

    badges = [
        dbc.Badge(f"{counts['RED']} RED", color="danger", pill=True, className="px-2 py-1"),
        dbc.Badge(f"{counts['AMBER']} AMBER", color="warning", pill=True, className="px-2 py-1"),
        dbc.Badge(f"{counts['GREEN']} GREEN", color="success", pill=True, className="px-2 py-1"),
    ]

    leading = [i for i in items if i.get("category") == "leading"]
    diagnostic = [i for i in items if i.get("category") == "diagnostic"]

    sections: List[Any] = []
    if leading:
        sections.append(
            html.Div(
                "LEADING KRIs (Early Warning)",
                className="text-uppercase text-muted fw-bold mb-2",
                style={"fontSize": "11px", "letterSpacing": "0.05em"},
            )
        )
        sections.append(dbc.Row([_single_kri_tile(i) for i in leading], className="g-2 mb-2"))
    if diagnostic:
        sections.append(
            html.Div(
                "DIAGNOSTIC KRIs (Structural & Root Cause)",
                className="text-uppercase text-muted fw-bold mb-2 mt-1",
                style={"fontSize": "11px", "letterSpacing": "0.05em"},
            )
        )
        sections.append(dbc.Row([_single_kri_tile(i) for i in diagnostic], className="g-2"))

    return badges, html.Div(sections)
