"""Thin callbacks for the data-quality card."""

from typing import Any, Dict, List, Optional, Tuple

from src.ingestion import sqlite_store
from src.ingestion.data_quality import default_checks, run_data_quality_report
from src.viz.callbacks.shared import get_settings

_COLUMNS = [
    "check_name", "description", "affected_rows", "total_rows", "affected_fraction", "examples",
]


def load_data_quality_report(n_clicks: Optional[int]) -> List[dict]:
    """Reads raw transactions directly, so this works even before the
    pipeline has run."""
    db_paths, model_params = get_settings()
    raw_data = sqlite_store.read_table(db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows)
    checks = default_checks(
        source=model_params.source,
        target=model_params.target,
        calc_field=model_params.calc_field,
        country_code_fields=model_params.country_code_fields,
        entity_type_fields=model_params.entity_type_fields,
    )
    issues = run_data_quality_report(raw_data, checks)
    return [
        {
            "check_name": issue.check_name,
            "description": issue.description,
            "affected_rows": issue.affected_rows,
            "total_rows": issue.total_rows,
            "affected_fraction": round(issue.affected_fraction, 4),
            "examples": ", ".join(issue.examples),
        }
        for issue in issues
    ]


def render_data_quality_table(
    rows: Optional[List[dict]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    columns = [{"name": col, "id": col} for col in _COLUMNS]
    if not rows:
        return [], columns
    return [{col: record.get(col) for col in _COLUMNS} for record in rows], columns
