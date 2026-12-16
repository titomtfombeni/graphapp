"""Formal Key Risk Indicator (KRI) registry, thresholds, RAG evaluation, and persistence.

Mirrors the structural-typing ``Protocol`` pattern used by ``RiskSignal`` and
``DataQualityCheck`` across this codebase: every KRI produces a typed
``KRIResult`` with explicit leading/diagnostic classification, Green/Amber/Red
(RAG) thresholds, governance owner, escalation action, and top entity drivers.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence

import pandas as pd
from pydantic import BaseModel, model_validator

from src.ingestion import sqlite_store

KRIDirection = Literal["higher_is_worse", "lower_is_worse"]
KRICategory = Literal["leading", "diagnostic"]
KRIDomain = Literal["aml", "tprm"]
RAGStatus = Literal["GREEN", "AMBER", "RED"]


class KRIThreshold(BaseModel):
    """Amber and Red thresholds for a single KRI."""

    amber: float
    red: float
    direction: KRIDirection = "higher_is_worse"

    @model_validator(mode="after")
    def _validate_ordering(self) -> "KRIThreshold":
        if self.direction == "higher_is_worse" and self.amber > self.red:
            raise ValueError(
                f"For higher_is_worse, amber ({self.amber}) must be <= red ({self.red})"
            )
        if self.direction == "lower_is_worse" and self.amber < self.red:
            raise ValueError(
                f"For lower_is_worse, amber ({self.amber}) must be >= red ({self.red})"
            )
        return self

    def evaluate(self, value: float) -> RAGStatus:
        """Classify ``value`` into GREEN, AMBER, or RED."""
        if self.direction == "higher_is_worse":
            if value >= self.red:
                return "RED"
            if value >= self.amber:
                return "AMBER"
            return "GREEN"
        if value <= self.red:
            return "RED"
        if value <= self.amber:
            return "AMBER"
        return "GREEN"


@dataclass
class KRIResult:
    """Evaluated snapshot of one formalised Key Risk Indicator."""

    kri_id: str
    name: str
    domain: KRIDomain
    category: KRICategory
    description: str
    value: float
    unit: str
    amber_threshold: float
    red_threshold: float
    direction: KRIDirection
    rag_status: RAGStatus
    owner: str
    escalation_action: str
    top_drivers: List[str] = field(default_factory=list)

    @property
    def formatted_value(self) -> str:
        return format_kri_value(self.value, self.unit)

    @property
    def formatted_thresholds(self) -> str:
        op = ">=" if self.direction == "higher_is_worse" else "<="
        amber_str = format_kri_value(self.amber_threshold, self.unit)
        red_str = format_kri_value(self.red_threshold, self.unit)
        return f"Amber {op} {amber_str} | Red {op} {red_str}"


def format_kri_value(value: float, unit: str) -> str:
    """Human-readable representation of a KRI metric value."""
    if unit == "%":
        return f"{value * 100:.1f}%"
    if unit == "count":
        return f"{int(round(value)):,}"
    if unit == "ZAR":
        if abs(value) >= 1e9:
            return f"R{value / 1e9:.2f}B"
        if abs(value) >= 1e6:
            return f"R{value / 1e6:.1f}M"
        return f"R{value:,.0f}"
    if unit == "USD":
        if abs(value) >= 1e9:
            return f"${value / 1e9:.2f}B"
        if abs(value) >= 1e6:
            return f"${value / 1e6:.1f}M"
        return f"${value:,.0f}"
    return f"{value:.3f}"


def summarize_rag_counts(results: Sequence[KRIResult]) -> Dict[str, int]:
    """Count RED, AMBER, and GREEN indicators across a scorecard."""
    counts = {"RED": 0, "AMBER": 0, "GREEN": 0}
    for item in results:
        counts[item.rag_status] = counts.get(item.rag_status, 0) + 1
    return counts


def kri_results_to_frame(
    results: Sequence[KRIResult],
    evaluated_at: Optional[str] = None,
    run_id: Optional[str] = None,
) -> pd.DataFrame:
    """Convert evaluated KRI results into a tabular DataFrame suitable for SQLite persistence."""
    ts = evaluated_at or datetime.now().isoformat(timespec="seconds")
    rows = [
        {
            "evaluated_at": ts,
            "run_id": run_id or "",
            "kri_id": item.kri_id,
            "name": item.name,
            "domain": item.domain,
            "category": item.category,
            "value": float(item.value),
            "unit": item.unit,
            "amber_threshold": float(item.amber_threshold),
            "red_threshold": float(item.red_threshold),
            "direction": item.direction,
            "rag_status": item.rag_status,
            "owner": item.owner,
            "top_drivers": "; ".join(item.top_drivers),
        }
        for item in results
    ]
    return pd.DataFrame(rows)


def persist_kri_snapshot(
    results: Sequence[KRIResult],
    db_url: Path,
    table_name: str,
    run_id: Optional[str] = None,
) -> str:
    """Append an evaluated KRI scorecard snapshot to ``table_name`` in SQLite."""
    ts = datetime.now().isoformat(timespec="seconds")
    frame = kri_results_to_frame(results, evaluated_at=ts, run_id=run_id)
    sqlite_store.append_table(frame, db_url, table_name)
    return ts


def read_kri_history(db_url: Path, table_name: str, limit: int = 500) -> pd.DataFrame:
    """Read persisted KRI history snapshots, returning an empty frame if none exist yet."""
    try:
        frame = sqlite_store.read_table(db_url, table_name, limit)
    except Exception:
        return pd.DataFrame(
            columns=[
                "evaluated_at",
                "run_id",
                "kri_id",
                "name",
                "domain",
                "category",
                "value",
                "unit",
                "amber_threshold",
                "red_threshold",
                "direction",
                "rag_status",
                "owner",
                "top_drivers",
            ]
        )
    if "evaluated_at" in frame.columns:
        return frame.sort_values(["evaluated_at", "kri_id"], ascending=[False, True]).reset_index(
            drop=True
        )
    return frame
