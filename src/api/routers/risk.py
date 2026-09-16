from typing import List, Optional

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.risk import RiskRecord, risk_records_from_frame
from src.config import DBPaths, ModelParams
from src.graphs.centrality import centrality_table
from src.graphs.loading import load_graph_from_store
from src.graphs.temporal import pass_through_history
from src.ingestion import sqlite_store
from src.models.risk_scoring import RiskContext, RiskWeights, compute_risk_scores
from src.transforms.temporal import split_into_windows

router = APIRouter(prefix="/risk", tags=["risk"])


# Plain `def`: CPU-bound (NetworkX centrality + pandas), dispatched to the
# thread pool rather than blocking the event loop.
#
# Weights are exposed here as named query params for the built-in signals -
# a discoverable API surface - but internally become the same open-ended
# RiskWeights dict any registered signal (including future custom ones) uses.
@router.get("/scores", response_model=List[RiskRecord])
def get_risk_scores(
    window: str = Query("M", description="Pandas offset alias for the pass-through history window"),
    tolerance: float = Query(0.1, ge=0, le=1),
    betweenness_weight: float = Query(1.0, ge=0),
    pagerank_weight: float = Query(1.0, ge=0),
    pass_through_weight: float = Query(1.0, ge=0),
    amount_dispersion_weight: float = Query(1.0, ge=0),
    fan_out_weight: float = Query(1.0, ge=0),
    lifespan_burst_weight: float = Query(1.0, ge=0),
    top_n: Optional[int] = Query(
        None, ge=1, description="Limit to the top N highest-risk accounts"
    ),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[RiskRecord]:
    graph = load_graph_from_store(db_paths, model_params)
    centrality = centrality_table(graph, extended=True)
    node_table = sqlite_store.read_table(
        db_paths.db_url, db_paths.node_data_table, db_paths.max_rows
    )
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    windows = split_into_windows(raw_data, model_params.date_field, window)
    history = pass_through_history(windows, model_params, tolerance)

    context = RiskContext(
        centrality_table=centrality,
        node_table=node_table,
        pass_through_history=history,
        nodes_col=model_params.nodes_col,
        source=model_params.source,
        target=model_params.target,
        raw_data=raw_data,
        date_field=model_params.date_field,
    )
    weights = RiskWeights(
        weights={
            "betweenness": betweenness_weight,
            "pagerank": pagerank_weight,
            "pass_through": pass_through_weight,
            "amount_dispersion": amount_dispersion_weight,
            "fan_out": fan_out_weight,
            "lifespan_burst": lifespan_burst_weight,
        }
    )
    scores = compute_risk_scores(context, weights=weights)
    if top_n is not None:
        scores = scores.head(top_n)

    return risk_records_from_frame(scores)
