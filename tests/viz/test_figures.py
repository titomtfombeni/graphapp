from src.viz.figures import build_network_figure, build_timeline_figure, empty_figure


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
