import networkx as nx

from src.graphs.centrality import (
    basic_centrality,
    centrality_table,
    full_centrality,
    node_degree_table,
)


def _star_graph() -> nx.Graph:
    # centre "A" connected to three leaves - degree(A) == 3, degree(leaf) == 1
    return nx.star_graph(["A", "B", "C", "D"])


def test_node_degree_table():
    graph = _star_graph()
    table = node_degree_table(graph).set_index("nodes")
    assert table.loc["A", "degrees"] == 3


def test_basic_centrality_reports_degree():
    graph = _star_graph()
    table = basic_centrality(graph).set_index("NodeNames")
    assert table.loc["A", "Degree_Centrality_Nbrs"] == 3


def test_full_centrality_adds_extended_columns():
    graph = _star_graph()
    table = full_centrality(graph)
    for col in ["Degree_Centrality", "Betweenness_Centrality", "PageRank"]:
        assert col in table.columns


def test_full_centrality_betweenness_sample_size_caps_at_graph_size():
    """A sample larger than the graph shouldn't error - k gets clamped."""
    graph = _star_graph()
    table = full_centrality(graph, betweenness_sample_size=10_000)
    assert len(table) == graph.number_of_nodes()


def test_centrality_table_extended_flag_actually_switches_output():
    """Regression test: the original code used `if ~normalised:` which is
    always truthy in Python regardless of the boolean value, so the extended
    branch was unreachable. Confirm the fixed version actually toggles."""
    graph = _star_graph()

    basic = centrality_table(graph, extended=False)
    extended = centrality_table(graph, extended=True)

    assert "PageRank" not in basic.columns
    assert "PageRank" in extended.columns
