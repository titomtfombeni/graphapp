import pandas as pd

from src.graphs.construction import build_graph


def test_build_graph_creates_expected_nodes_and_edges():
    edge_data = pd.DataFrame({"src": ["A", "B"], "tgt": ["B", "C"], "weight": [1, 2]})
    node_data = pd.DataFrame({"name": ["A", "B", "C"], "risk": [0.1, 0.5, 0.9]})

    graph = build_graph(edge_data, node_data, "src", "tgt", "name", "account")

    assert set(graph.nodes) == {"A", "B", "C"}
    assert set(graph.edges) == {("A", "B"), ("B", "C")}
    assert graph.nodes["A"]["risk"] == 0.1
    assert graph.nodes["A"]["type"] == "account"
    assert graph.edges["A", "B"]["weight"] == 1
