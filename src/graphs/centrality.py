"""Centrality metrics over a transaction graph."""

import networkx as nx
import pandas as pd

DEFAULT_SEED = 10374196
DEFAULT_BETWEENNESS_SAMPLE_SIZE = 500


def node_degree_table(graph: nx.Graph) -> pd.DataFrame:
    degrees = dict(graph.degree())
    return pd.DataFrame(degrees.items(), columns=["nodes", "degrees"])


def basic_centrality(graph: nx.Graph) -> pd.DataFrame:
    """Degree-only centrality - cheap enough for very large graphs."""
    degrees = dict(graph.degree)
    return pd.DataFrame(
        {"NodeNames": list(degrees.keys()), "Degree_Centrality_Nbrs": list(degrees.values())}
    )


def full_centrality(
    graph: nx.Graph,
    betweenness_sample_size: int = DEFAULT_BETWEENNESS_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Degree, PageRank, and betweenness centrality.

    Betweenness is approximated via random source-node sampling
    (``k=min(betweenness_sample_size, |V|)``) rather than computed exactly -
    exact betweenness is O(V*E) and takes ~60s on a graph of a few thousand
    nodes; sampling 500 sources gets a statistically close approximation in
    a few seconds. Closeness/load centrality (similarly expensive, and not
    used by anything else in this codebase - purely extra display columns)
    have been dropped rather than sped up; call them directly via
    ``networkx`` if you need them for a one-off analysis.
    """
    table = basic_centrality(graph)
    table["Degree_Centrality"] = list(nx.degree_centrality(graph).values())
    table["PageRank"] = list(nx.pagerank(graph).values())

    sample_size = min(betweenness_sample_size, graph.number_of_nodes())
    table["Betweenness_Centrality"] = list(
        nx.betweenness_centrality(
            graph, k=sample_size, seed=seed, normalized=True, endpoints=True
        ).values()
    )
    return table


def centrality_table(graph: nx.Graph, extended: bool = False) -> pd.DataFrame:
    """Degree centrality, or the full extended set when ``extended`` is True."""
    return full_centrality(graph) if extended else basic_centrality(graph)
