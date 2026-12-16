"""Tests for TPRM Dash sections, pure Plotly figure builders, and callbacks."""

from dash import dcc

from src.viz.sections import SECTIONS
from src.viz.tprm.callbacks import (
    render_tprm_cascade,
    render_tprm_corridor_sankey,
    render_tprm_network,
    render_tprm_summary,
    render_tprm_temporal,
)
from src.viz.tprm.figures import (
    build_cascade_bar_figure,
    build_tprm_incidents_figure,
    build_tprm_lifecycle_figure,
    build_tprm_network_figure,
    build_tprm_payments_figure,
)
from src.viz.tprm.sections import TPRM_SECTIONS


def test_tprm_sections_conform_and_have_globally_unique_store_ids():
    all_sections = [*SECTIONS, *TPRM_SECTIONS]
    store_ids = []
    for section in TPRM_SECTIONS:
        assert isinstance(section.name, str) and section.name
        stores = section.build_stores()
        assert all(isinstance(store, dcc.Store) for store in stores)
        assert section.build_component() is not None
    for section in all_sections:
        store_ids.extend(store.id for store in section.build_stores())
    assert len(store_ids) == len(set(store_ids))


def test_tprm_figure_builders_handle_empty_and_populated_inputs():
    assert build_tprm_network_figure([], [], {}, {}) is not None
    assert build_cascade_bar_figure([]) is not None
    assert build_tprm_incidents_figure([]) is not None
    assert build_tprm_lifecycle_figure([]) is not None
    assert build_tprm_payments_figure([]) is not None

    nodes = [
        {"node_id": "v1", "node_type": "vendor", "degree": 1, "hover": "Vendor 1"},
        {"node_id": "fp1", "node_type": "fourth_party", "degree": 1, "hover": "FP 1"},
    ]
    fig = build_tprm_network_figure(
        nodes,
        [("v1", "fp1")],
        {"v1": (0.0, 0.0), "fp1": (1.0, 1.0)},
        {"v1": "#1B9E77", "fp1": "#D95F02"},
    )
    assert len(fig.data) == 3  # edges + vendors + fourth parties


def test_tprm_callbacks_render_placeholders_when_empty():
    assert render_tprm_network(None, "risk", "ALL", 1) is not None
    assert "No TPRM graph" in render_tprm_summary(None)
    fig, c_data, c_cols, cl_data, cl_cols = render_tprm_cascade(None)
    assert fig is not None
    assert c_data == [] and c_cols == [] and cl_data == [] and cl_cols == []
    assert render_tprm_corridor_sankey([], "total") is not None
    inc, lc, pay = render_tprm_temporal(None)
    assert inc is not None and lc is not None and pay is not None
