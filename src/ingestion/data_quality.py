"""Data-quality checks over raw transaction data.

New checks are added by implementing ``DataQualityCheck`` and registering an
instance in ``DEFAULT_CHECKS`` (or passing a custom list to
``run_data_quality_report``) - mirrors the ``RiskSignal``/``Section``
protocol pattern used elsewhere in this codebase (structural typing, no
inheritance), so the reporting logic never needs to change when a check is
added.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence

import pandas as pd

_COUNTRY_CODE_PATTERN = re.compile(r"^[A-Z]{2}$")
_MAX_EXAMPLES = 5


@dataclass
class DataQualityIssue:
    check_name: str
    description: str
    affected_rows: int
    total_rows: int
    examples: List[str] = field(default_factory=list)

    @property
    def affected_fraction(self) -> float:
        return self.affected_rows / self.total_rows if self.total_rows else 0.0


class DataQualityCheck(Protocol):
    name: str
    description: str

    def run(self, data: pd.DataFrame) -> DataQualityIssue: ...


def _issue_from_mask(
    name: str, description: str, data: pd.DataFrame, mask: pd.Series,
    example_values: Optional[pd.Series] = None,
) -> DataQualityIssue:
    examples: List[str] = []
    if example_values is not None and mask.any():
        examples = sorted(set(example_values[mask].astype(str)))[:_MAX_EXAMPLES]
    return DataQualityIssue(
        check_name=name, description=description,
        affected_rows=int(mask.sum()), total_rows=len(data), examples=examples,
    )


class MissingRequiredFieldCheck:
    """Flags rows with a null/missing value in a required column."""

    def __init__(self, column: str):
        self.column = column
        self.name = f"missing_{column}"
        self.description = f"Rows with a missing value in '{column}'"

    def run(self, data: pd.DataFrame) -> DataQualityIssue:
        mask = data[self.column].isna()
        return _issue_from_mask(self.name, self.description, data, mask)


class NonPositiveAmountCheck:
    """Flags transactions with a zero or negative amount."""

    def __init__(self, column: str):
        self.column = column
        self.name = f"non_positive_{column}"
        self.description = f"Rows where '{column}' is zero or negative"

    def run(self, data: pd.DataFrame) -> DataQualityIssue:
        mask = data[self.column] <= 0
        return _issue_from_mask(self.name, self.description, data, mask, data[self.column])


class InvalidCategoryCheck:
    """Flags rows where a categorical column holds a value the data itself
    marks as invalid (e.g. an entity-type field with an "Invalid" category)."""

    def __init__(self, column: str, invalid_value: str = "Invalid"):
        self.column = column
        self.invalid_value = invalid_value
        self.name = f"invalid_category_{column}"
        self.description = f"'{column}' rows explicitly marked '{invalid_value}'"

    def run(self, data: pd.DataFrame) -> DataQualityIssue:
        mask = data[self.column] == self.invalid_value
        return _issue_from_mask(self.name, self.description, data, mask, data[self.column])


class MalformedCountryCodeCheck:
    """Flags values that aren't a well-formed 2-letter code or the explicit
    "unknown" placeholder - catches spreadsheet/export corruption (e.g. a
    numeric code mangled into "'33") without needing a full ISO-3166 country
    list. Note this is a *format* check, not membership validation: a
    2-letter value that isn't a real country code (e.g. a typo) would not
    be caught.
    """

    def __init__(self, column: str, unknown_marker: str = "UNKNOWN"):
        self.column = column
        self.unknown_marker = unknown_marker
        self.name = f"malformed_code_{column}"
        self.description = f"'{column}' values that aren't a 2-letter code or '{unknown_marker}'"

    def run(self, data: pd.DataFrame) -> DataQualityIssue:
        values = data[self.column].astype(str)
        is_well_formed = values.str.match(_COUNTRY_CODE_PATTERN) | (values == self.unknown_marker)
        mask = ~is_well_formed
        return _issue_from_mask(self.name, self.description, data, mask, values)


class DuplicateRowCheck:
    """Flags exact duplicate rows - could indicate double-counted
    transactions from an ingestion or export error."""

    name = "duplicate_rows"
    description = "Exact duplicate rows"

    def run(self, data: pd.DataFrame) -> DataQualityIssue:
        mask = data.duplicated(keep=False)
        examples = [str(i) for i in data.index[mask][:_MAX_EXAMPLES]]
        return DataQualityIssue(
            check_name=self.name, description=self.description,
            affected_rows=int(mask.sum()), total_rows=len(data), examples=examples,
        )


def run_data_quality_report(
    data: pd.DataFrame, checks: Sequence[DataQualityCheck]
) -> List[DataQualityIssue]:
    """Run every check and return issues ranked by how many rows they affect."""
    issues = [check.run(data) for check in checks]
    return sorted(issues, key=lambda issue: issue.affected_rows, reverse=True)


def default_checks(
    source: str, target: str, calc_field: str,
    country_code_fields: Sequence[str] = (), entity_type_fields: Sequence[str] = (),
) -> List[DataQualityCheck]:
    """The standard check set for this domain: required fields present,
    positive amounts, well-formed country codes, and no explicitly-invalid
    entity types - built from config rather than hardcoded column names."""
    checks: List[DataQualityCheck] = [
        MissingRequiredFieldCheck(source),
        MissingRequiredFieldCheck(target),
        MissingRequiredFieldCheck(calc_field),
        NonPositiveAmountCheck(calc_field),
        DuplicateRowCheck(),
    ]
    checks += [MalformedCountryCodeCheck(column) for column in country_code_fields]
    checks += [InvalidCategoryCheck(column) for column in entity_type_fields]
    return checks
