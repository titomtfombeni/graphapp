"""Centrality metrics over a transaction graph."""

import networkx as nx
import pandas as pd


def node_degree_table(graph: nx.Graph) -> pd.DataFrame:
    degrees = dict(graph.degree())
    return pd.DataFrame(degrees.items(), columns=["nodes", "degrees"])


def basic_centrality(graph: nx.Graph) -> pd.DataFrame:
    """Degree-only centrality - cheap enough for very large graphs."""
    degrees = dict(graph.degree)
    return pd.DataFrame(
        {"NodeNames": list(degrees.keys()), "Degree_Centrality_Nbrs": list(degrees.values())}
    )


def full_centrality(graph: nx.Graph) -> pd.DataFrame:
    """Degree, betweenness, closeness, load centrality and PageRank.

    Betweenness/closeness/load are O(V*E) or worse - expect this to be slow
    on graphs beyond a few tens of thousands of nodes.
    """
    table = basic_centrality(graph)
    table["Degree_Centrality"] = list(nx.degree_centrality(graph).values())
    table["Betweenness_Centrality"] = list(
        nx.betweenness_centrality(graph, normalized=True, endpoints=True).values()
    )
    table["Closeness_Centrality"] = list(nx.closeness_centrality(graph).values())
    table["Load_Centrality"] = list(nx.load_centrality(graph).values())
    table["PageRank"] = list(nx.pagerank(graph).values())
    return table


def centrality_table(graph: nx.Graph, extended: bool = False) -> pd.DataFrame:
    """Degree centrality, or the full extended set when ``extended`` is True."""
    return full_centrality(graph) if extended else basic_centrality(graph)
