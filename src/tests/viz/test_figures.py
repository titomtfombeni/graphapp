import pandas as pd

from src.viz.figures import (
    build_corridor_sankey_figure,
    build_network_figure,
    build_timeline_figure,
    empty_figure,
)


def test_build_network_figure_has_edge_and_node_traces():
    figure = build_network_figure(
        nodes=["A", "B"],
        edges=[("A", "B")],
        positions={"A": (0.0, 0.0), "B": (1.0, 1.0)},
        node_sizes={"A": 5.0, "B": 8.0},
        node_colours={"A": "#111111", "B": "#222222"},
        hover_text={"A": "A (degree 1)", "B": "B (degree 1)"},
    )
    assert len(figure.data) == 2  # edge trace + node trace
    node_trace = figure.data[1]
    assert list(node_trace.marker.color) == ["#111111", "#222222"]


def test_empty_figure_has_annotation():
    figure = empty_figure("nothing loaded")
    assert figure.layout.annotations[0].text == "nothing loaded"


def test_build_timeline_figure_has_two_series():
    snapshots = [
        {"window": "2023-01", "node_count": 3, "edge_count": 2, "density": 0.5},
        {"window": "2023-02", "node_count": 5, "edge_count": 4, "density": 0.4},
    ]
    figure = build_timeline_figure(snapshots)
    assert len(figure.data) == 2
    assert list(figure.data[0].y) == [3, 5]
    assert list(figure.data[1].y) == [2, 4]


def _corridors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_region": ["GB", "GB", "AZ"],
            "target_region": ["GB", "TR", "GB"],
            "total": [100.0, 50.0, 20.0],
        }
    )


def test_build_corridor_sankey_figure_distinguishes_self_corridor_nodes():
    figure = build_corridor_sankey_figure(_corridors(), value_field="total", top_n=15)
    sankey = figure.data[0]
    # GB appears as both source and target but must be two distinct nodes.
    assert "GB (source)" in sankey.node.label
    assert "GB (target)" in sankey.node.label
    assert len(set(sankey.node.label)) == len(sankey.node.label)  # no duplicate node labels


def test_build_corridor_sankey_figure_link_values_match_input():
    figure = build_corridor_sankey_figure(_corridors(), value_field="total", top_n=15)
    assert sorted(figure.data[0].link.value) == [20.0, 50.0, 100.0]


def test_build_corridor_sankey_figure_buckets_remainder_as_other():
    figure = build_corridor_sankey_figure(_corridors(), value_field="total", top_n=1)
    sankey = figure.data[0]
    assert "Other (source)" in sankey.node.label
    assert "Other (target)" in sankey.node.label
    # top_n=1 keeps the GB->GB link (100.0); the other two (50+20=70) become "Other".
    assert sorted(sankey.link.value) == [70.0, 100.0]


def test_build_corridor_sankey_figure_empty_input():
    empty = pd.DataFrame(columns=["source_region", "target_region", "total"])
    figure = build_corridor_sankey_figure(empty)
    assert figure.layout.annotations[0].text == "No corridor data"
