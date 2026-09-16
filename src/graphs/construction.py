"""Build a NetworkX graph from edge/node summary tables."""

import networkx as nx
import pandas as pd


def build_graph(
    edge_data: pd.DataFrame,
    node_data: pd.DataFrame,
    source: str,
    target: str,
    node_field: str,
    node_type: str,
) -> nx.Graph:
    """Build an undirected graph, attaching every column of ``node_data`` and
    ``edge_data`` as node/edge attributes respectively."""
    edge_pairs = list(zip(edge_data[source], edge_data[target], strict=True))
    edge_attrs = edge_data.set_index([source, target]).T.to_dict()

    graph = nx.Graph()

    nodes = [
        (attrs[node_field], attrs) for attrs in node_data.to_dict(orient="records")
    ]
    graph.add_nodes_from(nodes, nodeattr=True, type=node_type)
    graph.add_edges_from(edge_pairs)
    nx.set_edge_attributes(graph, edge_attrs)

    return graph
