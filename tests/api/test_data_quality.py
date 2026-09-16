def test_data_quality_report_flags_expected_issues(client, seeded_data_quality_data):
    response = client.get("/data-quality/report")
    assert response.status_code == 200

    by_name = {row["check_name"]: row for row in response.json()}

    assert by_name["missing_payer"]["affected_rows"] == 1
    assert by_name["non_positive_amount"]["affected_rows"] == 1
    assert by_name["duplicate_rows"]["affected_rows"] == 2
    assert by_name["malformed_code_payer_bank_country"]["affected_rows"] == 1
    assert "'33" in by_name["malformed_code_payer_bank_country"]["examples"]
    assert by_name["invalid_category_payer_type"]["affected_rows"] == 1


def test_data_quality_report_sorted_by_affected_rows_descending(client, seeded_data_quality_data):
    response = client.get("/data-quality/report")
    counts = [row["affected_rows"] for row in response.json()]
    assert counts == sorted(counts, reverse=True)


def test_data_quality_report_does_not_require_pipeline_run(client, seeded_data_quality_data):
    response = client.get("/data-quality/report")
    assert response.status_code == 200


def test_data_quality_report_affected_fraction_computed(client, seeded_data_quality_data):
    response = client.get("/data-quality/report")
    by_name = {row["check_name"]: row for row in response.json()}
    # 4 total rows, 1 non-positive amount -> 0.25
    assert by_name["non_positive_amount"]["affected_fraction"] == 0.25
