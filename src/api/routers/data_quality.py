from typing import List

from fastapi import APIRouter, Depends

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.data_quality import DataQualityIssueRecord, data_quality_records_from_issues
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store
from src.ingestion.data_quality import default_checks, run_data_quality_report

router = APIRouter(prefix="/data-quality", tags=["data-quality"])


# Plain `def`: pandas boolean masks over the full table are CPU-bound,
# dispatched to the thread pool. Reads raw transactions directly, so this
# works even before /pipeline/run.
@router.get("/report", response_model=List[DataQualityIssueRecord])
def get_data_quality_report(
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[DataQualityIssueRecord]:
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    checks = default_checks(
        source=model_params.source,
        target=model_params.target,
        calc_field=model_params.calc_field,
        country_code_fields=model_params.country_code_fields,
        entity_type_fields=model_params.entity_type_fields,
    )
    issues = run_data_quality_report(raw_data, checks)
    return data_quality_records_from_issues(issues)
