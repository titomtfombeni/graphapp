import pandas as pd
from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.temporal import (
    PassThroughRecord,
    TemporalSnapshot,
    pass_through_records_from_frame,
    temporal_snapshots_from_frame,
)
from src.config import DBPaths, ModelParams
from src.graphs.temporal import (
    build_temporal_graphs,
    detect_pass_through_accounts,
    snapshot_summary_table,
)
from src.ingestion import sqlite_store
from src.transforms.temporal import split_into_windows

router = APIRouter(prefix="/temporal", tags=["temporal"])


def _windows(db_paths: DBPaths, model_params: ModelParams, window: str) -> dict:
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    return split_into_windows(raw_data, model_params.date_field, window)


# Plain `def`s: CPU-bound pandas/NetworkX work, dispatched to the thread pool.


@router.get("/snapshots", response_model=list[TemporalSnapshot])
def get_snapshots(
    window: str = Query("M", description="Pandas offset alias: D, W, M, Q, ..."),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> list[TemporalSnapshot]:
    windows = _windows(db_paths, model_params, window)
    graphs = build_temporal_graphs(windows, model_params)
    return temporal_snapshots_from_frame(snapshot_summary_table(graphs))


@router.get("/pass-through", response_model=list[PassThroughRecord])
def get_pass_through(
    window: str = Query("M"),
    tolerance: float = Query(0.1, ge=0, le=1),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> list[PassThroughRecord]:
    windows = _windows(db_paths, model_params, window)

    flagged = []
    for label, window_data in windows.items():
        result = detect_pass_through_accounts(window_data, model_params, tolerance)
        result = result[result["is_pass_through"]].copy()
        result.insert(0, "window", label)
        flagged.append(result)

    combined = pd.concat(flagged, ignore_index=True) if flagged else pd.DataFrame(
        columns=["window", "account", "inflow", "outflow", "pass_through_ratio", "is_pass_through"]
    )
    return pass_through_records_from_frame(combined)
