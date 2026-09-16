import networkx as nx

from src.graphs.community import (
    community_sizes,
    community_table,
    detect_communities,
    modularity_score,
)


def _two_cliques_graph() -> nx.Graph:
    """Two tightly-knit clusters {A,B,C} and {X,Y,Z} joined by one weak bridge."""
    graph = nx.Graph()
    graph.add_edges_from([("A", "B"), ("B", "C"), ("A", "C")])
    graph.add_edges_from([("X", "Y"), ("Y", "Z"), ("X", "Z")])
    graph.add_edge("C", "X")
    return graph


def test_detect_communities_separates_distinct_clusters():
    graph = _two_cliques_graph()
    assignment = detect_communities(graph)

    assert assignment["A"] == assignment["B"] == assignment["C"]
    assert assignment["X"] == assignment["Y"] == assignment["Z"]
    assert assignment["A"] != assignment["X"]


def test_detect_communities_covers_every_node():
    graph = _two_cliques_graph()
    assignment = detect_communities(graph)
    assert set(assignment.keys()) == set(graph.nodes)


def test_community_sizes():
    graph = _two_cliques_graph()
    assignment = detect_communities(graph)
    sizes = community_sizes(assignment)
    assert sum(sizes.values()) == graph.number_of_nodes()
    assert len(sizes) == 2  # two communities...
    assert list(sizes.values()) == [3, 3]  # ...each of size 3


def test_modularity_score_is_positive_for_clear_structure():
    graph = _two_cliques_graph()
    assignment = detect_communities(graph)
    assert modularity_score(graph, assignment) > 0


def test_community_table_shape_and_size_column():
    graph = _two_cliques_graph()
    table = community_table(graph).set_index("NodeNames")
    assert table.loc["A", "Community"] == table.loc["B", "Community"]
    assert table.loc["A", "CommunitySize"] == 3
