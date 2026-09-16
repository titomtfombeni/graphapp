from typing import List

from pydantic import BaseModel

from src.ingestion.data_quality import DataQualityIssue


class DataQualityIssueRecord(BaseModel):
    check_name: str
    description: str
    affected_rows: int
    total_rows: int
    affected_fraction: float
    examples: List[str]


def data_quality_records_from_issues(
    issues: List[DataQualityIssue],
) -> List[DataQualityIssueRecord]:
    return [
        DataQualityIssueRecord(
            check_name=issue.check_name,
            description=issue.description,
            affected_rows=issue.affected_rows,
            total_rows=issue.total_rows,
            affected_fraction=issue.affected_fraction,
            examples=issue.examples,
        )
        for issue in issues
    ]
