"""Thin Dash callbacks for the AML and TPRM top-of-dashboard KRI RAG scorecards."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config import DBPaths, ModelParams, TPRMConfig
from src.models.aml_kri import build_aml_kri_context, evaluate_aml_kris
from src.models.kri import KRIResult
from src.models.tprm_kri import build_tprm_kri_context, evaluate_tprm_kris
from src.viz.components.kri_scorecard import render_kri_scorecard_body


def _serialize_kris(results: Sequence[KRIResult]) -> List[Dict[str, Any]]:
    return [
        {
            "kri_id": r.kri_id,
            "name": r.name,
            "domain": r.domain,
            "category": r.category,
            "description": r.description,
            "value": r.value,
            "formatted_value": r.formatted_value,
            "unit": r.unit,
            "formatted_thresholds": r.formatted_thresholds,
            "rag_status": r.rag_status,
            "owner": r.owner,
            "escalation_action": r.escalation_action,
            "top_drivers": r.top_drivers,
        }
        for r in results
    ]


def load_aml_kri_store(n_clicks: Optional[int]) -> List[Dict[str, Any]]:
    try:
        context = build_aml_kri_context(DBPaths(), ModelParams(), window="M")
        results = evaluate_aml_kris(context)
        return _serialize_kris(results)
    except Exception:
        return []


def load_tprm_kri_store(n_clicks: Optional[int]) -> List[Dict[str, Any]]:
    try:
        context = build_tprm_kri_context(TPRMConfig(), window="Q")
        results = evaluate_tprm_kris(context)
        return _serialize_kris(results)
    except Exception:
        return []


def render_kri_scorecard(
    items: Optional[List[Dict[str, Any]]],
) -> Tuple[List[Any], Any]:
    return render_kri_scorecard_body(items or [])
