import numpy as np
import pandas as pd

from src.ingestion.data_quality import (
    DataQualityIssue,
    DuplicateRowCheck,
    InvalidCategoryCheck,
    MalformedCountryCodeCheck,
    MissingRequiredFieldCheck,
    NonPositiveAmountCheck,
    default_checks,
    run_data_quality_report,
)


def test_data_quality_issue_affected_fraction():
    issue = DataQualityIssue("x", "desc", affected_rows=5, total_rows=20)
    assert issue.affected_fraction == 0.25


def test_data_quality_issue_affected_fraction_zero_total_rows():
    issue = DataQualityIssue("x", "desc", affected_rows=0, total_rows=0)
    assert issue.affected_fraction == 0.0


def test_missing_required_field_check():
    data = pd.DataFrame({"amount": [1.0, np.nan, 3.0]})
    issue = MissingRequiredFieldCheck("amount").run(data)
    assert issue.affected_rows == 1
    assert issue.total_rows == 3


def test_non_positive_amount_check():
    data = pd.DataFrame({"amount": [10.0, 0.0, -5.0, 3.0]})
    issue = NonPositiveAmountCheck("amount").run(data)
    assert issue.affected_rows == 2
    assert set(issue.examples) == {"0.0", "-5.0"}


def test_invalid_category_check():
    data = pd.DataFrame({"payer_type": ["Company", "Invalid", "Person", "Invalid"]})
    issue = InvalidCategoryCheck("payer_type").run(data)
    assert issue.affected_rows == 2
    assert issue.examples == ["Invalid"]


def test_malformed_country_code_check_flags_non_iso_and_keeps_unknown():
    data = pd.DataFrame({"country": ["GB", "US", "'33", "0", "UNKNOWN"]})
    issue = MalformedCountryCodeCheck("country").run(data)
    assert issue.affected_rows == 2
    assert set(issue.examples) == {"'33", "0"}


def test_malformed_country_code_check_no_issues_when_all_valid():
    data = pd.DataFrame({"country": ["GB", "US", "UNKNOWN"]})
    issue = MalformedCountryCodeCheck("country").run(data)
    assert issue.affected_rows == 0
    assert issue.examples == []


def test_duplicate_row_check():
    data = pd.DataFrame({"a": [1, 2, 1, 3], "b": ["x", "y", "x", "z"]})
    issue = DuplicateRowCheck().run(data)
    assert issue.affected_rows == 2  # both copies of the (1, "x") row


def test_duplicate_row_check_no_duplicates():
    data = pd.DataFrame({"a": [1, 2, 3]})
    issue = DuplicateRowCheck().run(data)
    assert issue.affected_rows == 0


def test_run_data_quality_report_ranks_by_affected_rows_descending():
    data = pd.DataFrame(
        {
            "amount": [10.0, -1.0, -2.0, np.nan],
            "country": ["GB", "'33", "US", "UNKNOWN"],
        }
    )
    checks = [
        NonPositiveAmountCheck("amount"),  # 2 affected
        MissingRequiredFieldCheck("amount"),  # 1 affected
        MalformedCountryCodeCheck("country"),  # 1 affected
    ]
    report = run_data_quality_report(data, checks)
    assert report[0].check_name == "non_positive_amount"
    assert [issue.affected_rows for issue in report] == sorted(
        (issue.affected_rows for issue in report), reverse=True
    )


def test_default_checks_builds_expected_set():
    checks = default_checks(
        source="payer", target="beneficiary", calc_field="amount",
        country_code_fields=["payer_country"], entity_type_fields=["payer_type"],
    )
    names = {check.name for check in checks}
    assert "missing_payer" in names
    assert "missing_beneficiary" in names
    assert "missing_amount" in names
    assert "non_positive_amount" in names
    assert "duplicate_rows" in names
    assert "malformed_code_payer_country" in names
    assert "invalid_category_payer_type" in names


def test_default_checks_report_end_to_end():
    data = pd.DataFrame(
        {
            "payer": ["A", "A", None],
            "beneficiary": ["X", "X", "Y"],
            "amount": [10.0, 10.0, -5.0],
            "payer_country": ["GB", "GB", "'33"],
            "payer_type": ["Company", "Company", "Invalid"],
        }
    )
    checks = default_checks(
        "payer", "beneficiary", "amount",
        country_code_fields=["payer_country"], entity_type_fields=["payer_type"],
    )
    report = run_data_quality_report(data, checks)
    by_name = {issue.check_name: issue for issue in report}

    assert by_name["missing_payer"].affected_rows == 1
    assert by_name["non_positive_amount"].affected_rows == 1
    assert by_name["duplicate_rows"].affected_rows == 2  # rows 0 and 1 are identical
    assert by_name["malformed_code_payer_country"].affected_rows == 1
    assert by_name["invalid_category_payer_type"].affected_rows == 1
