"""Thin FastAPI router for AML Key Risk Indicators (KRIs) and history."""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.kri import (
    KRIHistoryRecord,
    KRIScorecardResponse,
    KRISnapshotResponse,
    kri_history_records_from_frame,
    kri_scorecard_response,
)
from src.config import DBPaths, ModelParams
from src.models.aml_kri import build_aml_kri_context, evaluate_aml_kris
from src.models.kri import (
    KRICategory,
    persist_kri_snapshot,
    read_kri_history,
    summarize_rag_counts,
)

router = APIRouter(prefix="/kri", tags=["kri"])


@router.get("", response_model=KRIScorecardResponse)
def get_aml_kris(
    window: str = Query("M", description="Pandas period alias for temporal pass-through checks"),
    tolerance: float = Query(0.1, ge=0.0, le=1.0),
    category: Optional[KRICategory] = Query(
        None, description="Optional filter: 'leading' or 'diagnostic'"
    ),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> KRIScorecardResponse:
    context = build_aml_kri_context(db_paths, model_params, window=window, tolerance=tolerance)
    results = evaluate_aml_kris(context, category=category)
    return kri_scorecard_response("aml", results)


@router.post("/snapshot", response_model=KRISnapshotResponse)
def snapshot_aml_kris(
    window: str = Query("M"),
    tolerance: float = Query(0.1, ge=0.0, le=1.0),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> KRISnapshotResponse:
    context = build_aml_kri_context(db_paths, model_params, window=window, tolerance=tolerance)
    results = evaluate_aml_kris(context)
    evaluated_at = persist_kri_snapshot(results, db_paths.db_url, db_paths.kri_history_table)
    return KRISnapshotResponse(
        domain="aml",
        evaluated_at=evaluated_at,
        recorded_count=len(results),
        summary_counts=summarize_rag_counts(results),
    )


@router.get("/history", response_model=List[KRIHistoryRecord])
def get_aml_kri_history(
    limit: int = Query(200, ge=1, le=5000),
    db_paths: DBPaths = Depends(get_db_paths),
) -> List[KRIHistoryRecord]:
    history = read_kri_history(db_paths.db_url, db_paths.kri_history_table, limit=limit)
    return kri_history_records_from_frame(history)
