from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.graph import (
    CentralityRecord,
    CommunityRecord,
    CommunitySummary,
    DegreeFlagRecord,
    GraphSummary,
    centrality_records_from_frame,
    community_records_from_frame,
    degree_flag_records_from_frame,
)
from src.config import DBPaths, ModelParams
from src.graphs.centrality import centrality_table
from src.graphs.community import community_table, detect_communities, modularity_score
from src.graphs.loading import load_graph_from_store
from src.graphs.styling import flag_by_degree
from src.ingestion import sqlite_store
from src.transforms.top_tables import top_n_by_m_neighbours

router = APIRouter(prefix="/graph", tags=["graph"])


# All handlers below are CPU-bound (NetworkX/pandas), so they are plain
# `def`s - FastAPI dispatches those to a worker thread instead of the
# event loop. Requires the pipeline to have run at least once.


@router.get("/summary", response_model=GraphSummary)
def get_summary(
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> GraphSummary:
    graph = load_graph_from_store(db_paths, model_params)
    return GraphSummary(node_count=graph.number_of_nodes(), edge_count=graph.number_of_edges())


@router.get("/centrality", response_model=List[CentralityRecord])
def get_centrality(
    extended: bool = Query(
        False, description="Include degree/PageRank/approximate-betweenness centrality"
    ),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[CentralityRecord]:
    graph = load_graph_from_store(db_paths, model_params)
    table = centrality_table(graph, extended=extended)
    return centrality_records_from_frame(table)


@router.get("/degree-flags", response_model=List[DegreeFlagRecord])
def get_degree_flags(
    threshold: int = Query(1, ge=0),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[DegreeFlagRecord]:
    graph = load_graph_from_store(db_paths, model_params)
    _, _, flags = flag_by_degree(graph, degree_threshold=threshold)
    return degree_flag_records_from_frame(flags)


@router.get("/communities", response_model=List[CommunityRecord])
def get_communities(
    resolution: float = Query(1.0, gt=0, description="Higher = more, smaller communities"),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[CommunityRecord]:
    graph = load_graph_from_store(db_paths, model_params)
    table = community_table(graph, resolution=resolution)
    return community_records_from_frame(table)


@router.get("/communities/summary", response_model=CommunitySummary)
def get_communities_summary(
    resolution: float = Query(1.0, gt=0),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> CommunitySummary:
    graph = load_graph_from_store(db_paths, model_params)
    assignment = detect_communities(graph, resolution=resolution)
    return CommunitySummary(
        community_count=len(set(assignment.values())),
        modularity=modularity_score(graph, assignment),
    )


@router.get("/top/{node}", response_model=List[Dict[str, Any]])
def get_top_counterparties(
    node: str,
    top_n: int = Query(5, ge=1, le=50),
    top_m: int = Query(5, ge=1, le=50),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[Dict[str, Any]]:
    edge_table = sqlite_store.read_table(
        db_paths.db_url, db_paths.edge_data_table, db_paths.max_rows
    )
    result = top_n_by_m_neighbours(
        edge_table, model_params.source, node, model_params.sort_by,
        model_params.target, top_n, top_m,
    )
    # calc_field holds the raw per-pair value array, not JSON-serialisable.
    result = result.drop(columns=[model_params.calc_field])
    return result.to_dict(orient="records")
