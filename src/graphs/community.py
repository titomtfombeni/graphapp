"""Community detection (Louvain) over a transaction graph.

Communities surface clusters of accounts that transact heavily with each
other - the standard first move beyond centrality for spotting AML rings,
since a ring often shows up as a dense, otherwise-unremarkable community.
"""

from typing import Any, Dict, List, Optional, Set

import networkx as nx
import pandas as pd

DEFAULT_SEED = 10374196


def detect_communities(
    graph: nx.Graph,
    weight: Optional[str] = None,
    resolution: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> Dict[Any, int]:
    """Assign every node to a community id via the Louvain algorithm.

    Higher ``resolution`` favours more, smaller communities; lower favours
    fewer, larger ones. ``weight`` names an edge attribute to weight by
    (e.g. "sum"), or None for an unweighted partition.
    """
    partition = nx.algorithms.community.louvain_communities(
        graph, weight=weight, resolution=resolution, seed=seed
    )
    return {node: community_id for community_id, nodes in enumerate(partition) for node in nodes}


def _assignment_to_partition(assignment: Dict[Any, int]) -> List[Set[Any]]:
    partition: Dict[int, Set[Any]] = {}
    for node, community_id in assignment.items():
        partition.setdefault(community_id, set()).add(node)
    return list(partition.values())


def modularity_score(
    graph: nx.Graph, assignment: Dict[Any, int], weight: Optional[str] = None
) -> float:
    """How much denser the detected communities are than random chance
    would predict; roughly 0.3+ indicates meaningful community structure."""
    return nx.algorithms.community.modularity(
        graph, _assignment_to_partition(assignment), weight=weight
    )


def community_sizes(assignment: Dict[Any, int]) -> Dict[int, int]:
    sizes: Dict[int, int] = {}
    for community_id in assignment.values():
        sizes[community_id] = sizes.get(community_id, 0) + 1
    return sizes


def community_table(
    graph: nx.Graph,
    weight: Optional[str] = None,
    resolution: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """One row per node: its community id and that community's size."""
    assignment = detect_communities(graph, weight=weight, resolution=resolution, seed=seed)
    sizes = community_sizes(assignment)
    return pd.DataFrame(
        {
            "NodeNames": list(assignment.keys()),
            "Community": list(assignment.values()),
            "CommunitySize": [sizes[c] for c in assignment.values()],
        }
    )
