"""Pydantic schemas for AML and TPRM Key Risk Indicator (KRI) endpoints."""

from datetime import datetime
from typing import Dict, List, Sequence

import pandas as pd
from pydantic import BaseModel

from src.models.kri import (
    KRICategory,
    KRIDirection,
    KRIDomain,
    KRIResult,
    RAGStatus,
    summarize_rag_counts,
)


class KRIRecord(BaseModel):
    kri_id: str
    name: str
    domain: KRIDomain
    category: KRICategory
    description: str
    value: float
    formatted_value: str
    unit: str
    amber_threshold: float
    red_threshold: float
    formatted_thresholds: str
    direction: KRIDirection
    rag_status: RAGStatus
    owner: str
    escalation_action: str
    top_drivers: List[str]


class KRIScorecardResponse(BaseModel):
    domain: KRIDomain
    evaluated_at: str
    summary_counts: Dict[str, int]
    kris: List[KRIRecord]


class KRISnapshotResponse(BaseModel):
    domain: KRIDomain
    evaluated_at: str
    recorded_count: int
    summary_counts: Dict[str, int]


class KRIHistoryRecord(BaseModel):
    evaluated_at: str
    run_id: str
    kri_id: str
    name: str
    domain: str
    category: str
    value: float
    unit: str
    amber_threshold: float
    red_threshold: float
    direction: str
    rag_status: str
    owner: str
    top_drivers: str


def kri_scorecard_response(
    domain: KRIDomain, results: Sequence[KRIResult], evaluated_at: str | None = None
) -> KRIScorecardResponse:
    ts = evaluated_at or datetime.now().isoformat(timespec="seconds")
    records = [
        KRIRecord(
            kri_id=r.kri_id,
            name=r.name,
            domain=r.domain,
            category=r.category,
            description=r.description,
            value=r.value,
            formatted_value=r.formatted_value,
            unit=r.unit,
            amber_threshold=r.amber_threshold,
            red_threshold=r.red_threshold,
            formatted_thresholds=r.formatted_thresholds,
            direction=r.direction,
            rag_status=r.rag_status,
            owner=r.owner,
            escalation_action=r.escalation_action,
            top_drivers=r.top_drivers,
        )
        for r in results
    ]
    return KRIScorecardResponse(
        domain=domain,
        evaluated_at=ts,
        summary_counts=summarize_rag_counts(results),
        kris=records,
    )


def kri_history_records_from_frame(frame: pd.DataFrame) -> List[KRIHistoryRecord]:
    return [
        KRIHistoryRecord(
            evaluated_at=str(row["evaluated_at"]),
            run_id=str(row.get("run_id", "")),
            kri_id=str(row["kri_id"]),
            name=str(row["name"]),
            domain=str(row["domain"]),
            category=str(row["category"]),
            value=float(row["value"]),
            unit=str(row["unit"]),
            amber_threshold=float(row["amber_threshold"]),
            red_threshold=float(row["red_threshold"]),
            direction=str(row["direction"]),
            rag_status=str(row["rag_status"]),
            owner=str(row["owner"]),
            top_drivers=str(row.get("top_drivers", "")),
        )
        for row in frame.to_dict(orient="records")
    ]
