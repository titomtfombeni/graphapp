"""Data-quality checks over Third-Party Risk Management (TPRM) tables.

Reuses ``DataQualityIssue`` from ``src.ingestion.data_quality`` so reporting
and API schemas stay consistent across domains.
"""

from typing import List, Optional, Protocol, Sequence

from src.ingestion.data_quality import (
    DataQualityIssue,
    MissingRequiredFieldCheck,
    NonPositiveAmountCheck,
)
from src.ingestion.tprm_store import TPRMDataset

_MAX_EXAMPLES = 5


class TPRMQualityCheck(Protocol):
    name: str
    description: str

    def run(self, dataset: TPRMDataset) -> DataQualityIssue: ...


class _VendorTableCheckAdapter:
    """Adapts a single-table ``DataQualityCheck`` to run on ``dataset.vendors``."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.name = f"vendors_{inner.name}"
        self.description = f"Vendors: {inner.description}"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        issue = self._inner.run(dataset.vendors)
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=issue.affected_rows,
            total_rows=issue.total_rows,
            examples=issue.examples,
        )


class DuplicateVendorNameCheck:
    """Flags distinct vendor IDs sharing the exact same legal name."""

    name = "duplicate_vendor_legal_names"
    description = "Distinct vendor records sharing an identical legal_name"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        vendors = dataset.vendors
        mask = vendors["legal_name"].duplicated(keep=False)
        examples = sorted(set(vendors.loc[mask, "legal_name"].astype(str)))[:_MAX_EXAMPLES]
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=int(mask.sum()),
            total_rows=len(vendors),
            examples=examples,
        )


class OrphanDependencyCheck:
    """Flags dependency links referencing unknown vendor or fourth-party IDs."""

    name = "orphan_dependencies"
    description = "Dependency edges pointing to a missing vendor_id or fourth_party_id"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        deps = dataset.dependencies
        known_vendors = set(dataset.vendors["vendor_id"])
        known_fps = set(dataset.fourth_parties["fourth_party_id"])
        mask = (~deps["vendor_id"].isin(known_vendors)) | (
            ~deps["fourth_party_id"].isin(known_fps)
        )
        examples = [
            f"{row.vendor_id}->{row.fourth_party_id}"
            for row in deps[mask].head(_MAX_EXAMPLES).itertuples(index=False)
        ]
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=int(mask.sum()),
            total_rows=len(deps),
            examples=examples,
        )


class UnmappedSubtierVendorCheck:
    """Flags vendors with zero recorded fourth-party dependencies (visibility blind spots)."""

    name = "vendors_without_fourth_party_mapping"
    description = "Vendors with no mapped fourth-party dependencies"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        vendors = dataset.vendors
        mapped = set(dataset.dependencies["vendor_id"])
        mask = ~vendors["vendor_id"].isin(mapped)
        examples = sorted(vendors.loc[mask, "legal_name"].astype(str))[:_MAX_EXAMPLES]
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=int(mask.sum()),
            total_rows=len(vendors),
            examples=examples,
        )


class NonCompliantVendorCheck:
    """Flags vendors currently marked non-compliant."""

    name = "non_compliant_vendors"
    description = "Vendors where is_compliant is False"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        vendors = dataset.vendors
        mask = ~vendors["is_compliant"].fillna(False).astype(bool)
        examples = sorted(vendors.loc[mask, "legal_name"].astype(str))[:_MAX_EXAMPLES]
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=int(mask.sum()),
            total_rows=len(vendors),
            examples=examples,
        )


class DisputedOrOverdueTransactionCheck:
    """Flags vendor transactions in Disputed or Overdue status."""

    name = "distressed_transactions"
    description = "Transactions with status in ('Disputed', 'Overdue')"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        tx = dataset.transactions
        mask = tx["status"].isin(["Disputed", "Overdue"])
        examples = sorted(set(tx.loc[mask, "vendor_id"].astype(str)))[:_MAX_EXAMPLES]
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=int(mask.sum()),
            total_rows=len(tx),
            examples=examples,
        )


class MissingRegulatorCheck:
    """Flags vendors without an assigned regulator."""

    name = "missing_regulator"
    description = "Vendors with a missing regulator value"

    def run(self, dataset: TPRMDataset) -> DataQualityIssue:
        vendors = dataset.vendors
        mask = vendors["regulator"].isna()
        examples = sorted(vendors.loc[mask, "legal_name"].astype(str))[:_MAX_EXAMPLES]
        return DataQualityIssue(
            check_name=self.name,
            description=self.description,
            affected_rows=int(mask.sum()),
            total_rows=len(vendors),
            examples=examples,
        )


def default_tprm_checks() -> List[TPRMQualityCheck]:
    """Standard TPRM data-quality and governance completeness checks."""
    return [
        _VendorTableCheckAdapter(MissingRequiredFieldCheck("legal_name")),
        _VendorTableCheckAdapter(MissingRequiredFieldCheck("sector")),
        _VendorTableCheckAdapter(MissingRequiredFieldCheck("country")),
        _VendorTableCheckAdapter(NonPositiveAmountCheck("exposure_amount")),
        DuplicateVendorNameCheck(),
        OrphanDependencyCheck(),
        UnmappedSubtierVendorCheck(),
        NonCompliantVendorCheck(),
        MissingRegulatorCheck(),
        DisputedOrOverdueTransactionCheck(),
    ]


def run_tprm_quality_report(
    dataset: TPRMDataset, checks: Optional[Sequence[TPRMQualityCheck]] = None
) -> List[DataQualityIssue]:
    """Run all TPRM checks and rank issues by affected row count descending."""
    active_checks = list(checks) if checks is not None else default_tprm_checks()
    issues = [check.run(dataset) for check in active_checks]
    return sorted(issues, key=lambda issue: issue.affected_rows, reverse=True)
