from src.viz.figures import build_network_figure, empty_figure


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
