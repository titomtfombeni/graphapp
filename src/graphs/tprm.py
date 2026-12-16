"""Bipartite Vendor <-> Fourth-Party dependency graph analytics for TPRM.

Reuses ``detect_communities`` and ``modularity_score`` from ``src.graphs.community``
and raises ``GraphNotBuiltError`` from ``src.graphs.loading`` when ``tprm.db``
has not yet been populated by ``TPRMPipeline``.
"""

from typing import Dict, Tuple

import networkx as nx
import pandas as pd

from src.config import TPRMConfig
from src.graphs.community import detect_communities, modularity_score
from src.graphs.loading import GraphNotBuiltError
from src.ingestion import sqlite_store

DEFAULT_SEED = 10374196


def build_tprm_graph(edge_table: pd.DataFrame, node_table: pd.DataFrame) -> nx.Graph:
    """Build the undirected bipartite Vendor <-> Fourth-Party dependency graph."""
    graph = nx.Graph()

    for attrs in node_table.to_dict(orient="records"):
        node_id = attrs["node_id"]
        graph.add_node(node_id, **attrs)

    for attrs in edge_table.to_dict(orient="records"):
        graph.add_edge(attrs["vendor_id"], attrs["fourth_party_id"], **attrs)

    return graph


def load_tprm_graph_from_store(config: TPRMConfig) -> nx.Graph:
    """Load the persisted TPRM dependency graph from ``config.db_url``."""
    try:
        edge_table = sqlite_store.read_table(
            config.db_url, config.edge_data_table, config.max_rows
        )
        node_table = sqlite_store.read_table(
            config.db_url, config.node_data_table, config.max_rows
        )
    except Exception as exc:
        raise GraphNotBuiltError(
            f"TPRM graph tables not found in {config.db_url}. Run the TPRM pipeline first."
        ) from exc

    return build_tprm_graph(edge_table, node_table)


def fourth_party_centrality_table(
    graph: nx.Graph,
    fourth_parties: pd.DataFrame,
    total_vendors: int,
) -> pd.DataFrame:
    """Degree (bipartite share of vendors), betweenness, PageRank, and eigenvector
    centrality for every fourth-party sub-provider in the dependency graph."""
    if graph.number_of_nodes() == 0 or fourth_parties.empty:
        return pd.DataFrame(
            columns=[
                "fourth_party_id",
                "legal_name",
                "type",
                "criticality",
                "dependent_vendor_count",
                "degree_centrality",
                "betweenness_centrality",
                "pagerank",
                "eigenvector_centrality",
            ]
        )

    denom = max(total_vendors, 1)
    betweenness = nx.betweenness_centrality(graph, normalized=True)
    pagerank = nx.pagerank(graph)
    try:
        eigenvector = nx.eigenvector_centrality(graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigenvector = nx.eigenvector_centrality_numpy(graph)

    rows = []
    for row in fourth_parties.itertuples(index=False):
        fp_id = row.fourth_party_id
        deg = int(graph.degree(fp_id)) if fp_id in graph else 0
        rows.append(
            {
                "fourth_party_id": fp_id,
                "legal_name": row.legal_name,
                "type": row.type,
                "criticality": row.criticality,
                "dependent_vendor_count": deg,
                "degree_centrality": deg / denom,
                "betweenness_centrality": float(betweenness.get(fp_id, 0.0)),
                "pagerank": float(pagerank.get(fp_id, 0.0)),
                "eigenvector_centrality": float(eigenvector.get(fp_id, 0.0)),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["dependent_vendor_count", "betweenness_centrality"], ascending=False)
        .reset_index(drop=True)
    )


def concentration_clusters(
    graph: nx.Graph,
    vendors: pd.DataFrame,
    fourth_parties: pd.DataFrame,
    resolution: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, Dict[str, int], float]:
    """Detect vendor concentration clusters sharing fourth-party dependencies via Louvain.

    Returns ``(cluster_summary_df, node_to_community_map, modularity)``.
    """
    # Partition only the connected component(s) that have edges so isolated
    # unmapped vendors don't form noisy single-node communities.
    connected_nodes = [n for n, d in graph.degree() if d > 0]
    subgraph = graph.subgraph(connected_nodes)
    if subgraph.number_of_edges() == 0:
        empty = pd.DataFrame(
            columns=[
                "cluster_id",
                "vendor_count",
                "fourth_party_count",
                "shared_fourth_parties",
                "combined_exposure",
                "combined_expected_loss",
                "top_sector",
            ]
        )
        return empty, {}, 0.0

    assignment: Dict[str, int] = detect_communities(subgraph, resolution=resolution, seed=seed)
    mod = float(modularity_score(subgraph, assignment))

    vendor_lookup = vendors.set_index("vendor_id")
    fp_lookup = fourth_parties.set_index("fourth_party_id")

    grouped_nodes: Dict[int, list[str]] = {}
    for node_id, cid in assignment.items():
        grouped_nodes.setdefault(cid, []).append(node_id)

    rows = []
    for cid, members in sorted(grouped_nodes.items()):
        v_ids = [m for m in members if m in vendor_lookup.index]
        fp_ids = [m for m in members if m in fp_lookup.index]
        if not v_ids:
            continue
        v_sub = vendor_lookup.loc[v_ids]
        top_sector = str(v_sub["sector"].mode().iloc[0]) if not v_sub["sector"].empty else "Unknown"
        fp_names = (
            sorted(fp_lookup.loc[fp_ids, "legal_name"].astype(str).tolist()) if fp_ids else []
        )
        rows.append(
            {
                "cluster_id": cid,
                "vendor_count": len(v_ids),
                "fourth_party_count": len(fp_ids),
                "shared_fourth_parties": "; ".join(fp_names[:5])
                + (f" (+{len(fp_names) - 5} more)" if len(fp_names) > 5 else ""),
                "combined_exposure": float(v_sub["exposure_amount"].sum()),
                "combined_expected_loss": float(v_sub["expected_loss"].sum()),
                "top_sector": top_sector,
            }
        )

    summary = (
        pd.DataFrame(rows)
        .sort_values("combined_exposure", ascending=False)
        .reset_index(drop=True)
    )
    return summary, assignment, mod
