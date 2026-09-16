from typing import List, Optional

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.corridors import CorridorRecord, corridor_records_from_frame
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store
from src.transforms.corridors import corridor_summary

router = APIRouter(prefix="/corridors", tags=["corridors"])


# Plain `def`: pandas groupby is CPU-bound, dispatched to the thread pool.
# Reads raw transactions directly, so this works even before /pipeline/run.
@router.get("/summary", response_model=List[CorridorRecord])
def get_corridor_summary(
    top_n: Optional[int] = Query(
        None, ge=1, description="Limit to the top N corridors by total amount"
    ),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[CorridorRecord]:
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    summary = corridor_summary(
        raw_data, model_params.source_region, model_params.target_region, model_params.calc_field
    )
    if top_n is not None:
        summary = summary.head(top_n)

    return corridor_records_from_frame(summary)
