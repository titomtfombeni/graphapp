import sqlite3
from typing import List

import pandas as pd
from fastapi import APIRouter, Depends

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.pipeline import (
    PipelineRunRecord,
    PipelineRunResult,
    pipeline_run_records_from_frame,
)
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store
from src.pipeline import GraphPipeline

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


# Plain `def`s (not `async def`): this does CPU-bound pandas/SQLite work, so
# FastAPI runs it in the worker thread pool instead of on the event loop.
@router.post("/run", response_model=PipelineRunResult)
def run_pipeline(
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> PipelineRunResult:
    pipeline = GraphPipeline(db_paths, model_params)
    pipeline.run()
    assert pipeline.raw_data is not None
    assert pipeline.edge_table is not None
    assert pipeline.node_table is not None
    return PipelineRunResult(
        run_id=pipeline.run_id,
        raw_rows=len(pipeline.raw_data),
        edge_rows=len(pipeline.edge_table),
        node_rows=len(pipeline.node_table),
    )


@router.get("/runs", response_model=List[PipelineRunRecord])
def get_pipeline_runs(
    db_paths: DBPaths = Depends(get_db_paths),
) -> List[PipelineRunRecord]:
    """Run history - empty until /pipeline/run has been called at least once."""
    try:
        runs = sqlite_store.read_table(db_paths.db_url, db_paths.pipeline_runs_table)
    except (sqlite3.OperationalError, pd.errors.DatabaseError):
        return []
    return pipeline_run_records_from_frame(runs.sort_values("ran_at", ascending=False))
