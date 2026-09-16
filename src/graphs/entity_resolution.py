"""Cluster near-duplicate account names via connected components.

Each candidate pair from ``src.transforms.entity_resolution`` becomes an
edge in a similarity graph; each connected component is one candidate
duplicate cluster. This is a *review* tool, not an auto-merge - clusters
are for a human to confirm before any names are treated as the same entity.
"""

import networkx as nx
import pandas as pd


def build_similarity_graph(candidate_pairs: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        candidate_pairs[["name_a", "name_b", "similarity"]].itertuples(index=False, name=None)
    )
    return graph


def cluster_duplicate_candidates(candidate_pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per name that appears in at least one candidate pair, with the
    id and size of its duplicate cluster."""
    if candidate_pairs.empty:
        return pd.DataFrame(columns=["name", "cluster_id", "cluster_size"])

    graph = build_similarity_graph(candidate_pairs)
    rows = [
        {"name": name, "cluster_id": cluster_id, "cluster_size": len(component)}
        for cluster_id, component in enumerate(nx.connected_components(graph))
        for name in component
    ]
    return pd.DataFrame(rows).sort_values(["cluster_id", "name"]).reset_index(drop=True)


def choose_canonical_names(clustered: pd.DataFrame, name_frequencies: pd.Series) -> pd.DataFrame:
    """Add each cluster's most frequently-transacting name as ``canonical_name`` -
    a reasonable default suggestion, still subject to human confirmation."""
    if clustered.empty:
        return clustered.assign(canonical_name=pd.Series(dtype=str))

    with_frequency = clustered.copy()
    with_frequency["_frequency"] = with_frequency["name"].map(name_frequencies).fillna(0)

    canonical_by_cluster = (
        with_frequency.sort_values(["cluster_id", "_frequency"], ascending=[True, False])
        .groupby("cluster_id")["name"]
        .first()
    )
    with_frequency["canonical_name"] = with_frequency["cluster_id"].map(canonical_by_cluster)
    return with_frequency.drop(columns="_frequency")
