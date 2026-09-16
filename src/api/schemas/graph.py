"""Response schemas for the graph endpoints, plus small DataFrame -> schema
adapters so routers stay free of translation logic."""

from typing import List, Optional

import pandas as pd
from pydantic import BaseModel


class GraphSummary(BaseModel):
    node_count: int
    edge_count: int


class CentralityRecord(BaseModel):
    node: str
    degree: int
    degree_centrality: Optional[float] = None
    betweenness_centrality: Optional[float] = None
    # No longer computed (dropped for speed - see src.graphs.centrality.full_centrality)
    # but kept in the schema so existing consumers don't break; always null now.
    closeness_centrality: Optional[float] = None
    load_centrality: Optional[float] = None
    page_rank: Optional[float] = None


class DegreeFlagRecord(BaseModel):
    node: str
    degree: int
    node_size: float
    node_colour: str
    above_threshold: bool


class CommunityRecord(BaseModel):
    node: str
    community: int
    community_size: int


class CommunitySummary(BaseModel):
    community_count: int
    modularity: float


def centrality_records_from_frame(frame: pd.DataFrame) -> List[CentralityRecord]:
    return [
        CentralityRecord(
            node=str(row["NodeNames"]),
            degree=int(row["Degree_Centrality_Nbrs"]),
            degree_centrality=row.get("Degree_Centrality"),
            betweenness_centrality=row.get("Betweenness_Centrality"),
            closeness_centrality=row.get("Closeness_Centrality"),
            load_centrality=row.get("Load_Centrality"),
            page_rank=row.get("PageRank"),
        )
        for row in frame.to_dict(orient="records")
    ]


def degree_flag_records_from_frame(frame: pd.DataFrame) -> List[DegreeFlagRecord]:
    return [
        DegreeFlagRecord(
            node=str(row["nodes"]),
            degree=int(row["degrees"]),
            node_size=float(row["nodesizes"]),
            node_colour=row["nodecolours"],
            above_threshold=bool(row["positionflags"]),
        )
        for row in frame.to_dict(orient="records")
    ]


def community_records_from_frame(frame: pd.DataFrame) -> List[CommunityRecord]:
    return [
        CommunityRecord(
            node=str(row["NodeNames"]),
            community=int(row["Community"]),
            community_size=int(row["CommunitySize"]),
        )
        for row in frame.to_dict(orient="records")
    ]
