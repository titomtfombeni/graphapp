import networkx as nx

from src.graphs.styling import edge_colours, edge_weights, flag_by_degree, get_cmap, graph_layout


def _star_graph() -> nx.Graph:
    return nx.star_graph(["A", "B", "C", "D"])


def test_get_cmap_known_and_unknown_key():
    assert get_cmap("viridis") is not None
    assert get_cmap("not-a-real-map") == get_cmap("tab20b")


def test_edge_colours_and_weights_length_matches_edges():
    graph = _star_graph()
    assert len(edge_colours(graph)) == graph.number_of_edges()
    assert len(edge_weights(graph)) == graph.number_of_edges()


def test_graph_layout_returns_position_per_node():
    graph = _star_graph()
    layout = graph_layout(graph, layout="spring")
    assert set(layout.keys()) == set(graph.nodes)


def test_flag_by_degree_flags_hub_above_threshold():
    graph = _star_graph()
    _, colormap, flags = flag_by_degree(graph, degree_threshold=2, apply_filter=False)
    flags = flags.set_index("nodes")
    assert bool(flags.loc["A", "positionflags"]) is True
    assert bool(flags.loc["B", "positionflags"]) is False
    assert colormap is None


def test_flag_by_degree_filters_subgraph_when_requested():
    graph = _star_graph()
    filtered_graph, _, flags = flag_by_degree(graph, degree_threshold=2, apply_filter=True)
    assert set(filtered_graph.nodes) == {"A"}
    assert set(flags["nodes"]) == {"A"}


def test_flag_by_degree_uses_colormap_when_colour_type_given():
    graph = _star_graph()
    _, colormap, _ = flag_by_degree(graph, colour_type="viridis")
    assert colormap is get_cmap("viridis")
