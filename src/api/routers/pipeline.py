from fastapi import APIRouter, Depends

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.pipeline import PipelineRunResult
from src.config import DBPaths, ModelParams
from src.pipeline import GraphPipeline

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


# Plain `def` (not `async def`): this does CPU-bound pandas/SQLite work, so
# FastAPI runs it in the worker thread pool instead of on the event loop.
@router.post("/run", response_model=PipelineRunResult)
def run_pipeline(
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> PipelineRunResult:
    pipeline = GraphPipeline(db_paths, model_params)
    pipeline.run()
    return PipelineRunResult(
        raw_rows=len(pipeline.raw_data),
        edge_rows=len(pipeline.edge_table),
        node_rows=len(pipeline.node_table),
    )
