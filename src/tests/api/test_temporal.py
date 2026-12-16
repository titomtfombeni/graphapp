def test_temporal_snapshots_one_row_per_window(client, seeded_temporal_data):
    response = client.get("/temporal/snapshots", params={"window": "M"})
    assert response.status_code == 200

    body = response.json()
    windows = {row["window"] for row in body}
    assert windows == {"2023-01", "2023-02"}

    jan = next(row for row in body if row["window"] == "2023-01")
    assert jan["node_count"] == 3  # A, B, C
    assert jan["edge_count"] == 2  # A-B, B-C


def test_pass_through_flags_expected_account(client, seeded_temporal_data):
    # January: A->B (100), B->C (100) - B passes the full amount straight through.
    response = client.get(
        "/temporal/pass-through", params={"window": "M", "tolerance": 0.05}
    )
    assert response.status_code == 200

    flagged = response.json()
    assert any(row["account"] == "B" and row["window"] == "2023-01" for row in flagged)
    assert all(row["is_pass_through"] for row in flagged)


def test_temporal_snapshots_empty_db_returns_empty_list(client, db_paths):
    import pandas as pd

    from src.ingestion import sqlite_store

    sqlite_store.write_table(
        pd.DataFrame(columns=["payer", "beneficiary", "amount", "date"]),
        db_paths.db_url, db_paths.raw_data_table,
    )
    response = client.get("/temporal/snapshots")
    assert response.status_code == 200
    assert response.json() == []
