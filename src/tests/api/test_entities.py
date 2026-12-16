def test_duplicate_candidates_finds_reordered_name(client, seeded_duplicate_names_data):
    response = client.get("/entities/duplicates", params={"threshold": 90})
    assert response.status_code == 200

    body = response.json()
    names = {row["name"] for row in body}
    assert names == {"John Smith", "Smith John"}

    cluster_ids = {row["cluster_id"] for row in body}
    assert len(cluster_ids) == 1

    # "John Smith" appears twice as payer/beneficiary vs "Smith John" once -
    # the more frequent spelling should be the suggested canonical name.
    canonical = {row["canonical_name"] for row in body}
    assert canonical == {"John Smith"}


def test_duplicate_candidates_empty_when_threshold_too_strict(client, db_paths):
    import pandas as pd

    from src.ingestion import sqlite_store

    # "ACME Corp" vs "ACME Corpp" scores ~94.7, not a perfect 100.
    raw = pd.DataFrame(
        {"payer": ["ACME Corp"], "beneficiary": ["ACME Corpp"], "amount": [1.0]}
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)

    strict = client.get("/entities/duplicates", params={"threshold": 99})
    loose = client.get("/entities/duplicates", params={"threshold": 90})

    assert strict.json() == []
    assert len(loose.json()) == 2


def test_duplicate_candidates_does_not_require_pipeline_run(client, seeded_duplicate_names_data):
    # entity resolution reads raw transactions directly, not the pipeline's
    # edge/node tables, so it should work even before /pipeline/run.
    response = client.get("/entities/duplicates")
    assert response.status_code == 200
