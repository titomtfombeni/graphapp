def test_risk_scores_requires_pipeline_output(client):
    response = client.get("/risk/scores")
    assert response.status_code == 404


def test_risk_scores_returns_all_accounts_with_component_signals(client, seeded_temporal_data):
    client.post("/pipeline/run")

    response = client.get("/risk/scores", params={"window": "M"})
    assert response.status_code == 200

    body = response.json()
    accounts = {row["account"] for row in body}
    assert accounts == {"A", "B", "C", "D"}
    for row in body:
        assert 0.0 <= row["risk_score"] <= 1.0
        assert "fan_out_score" in row
        assert "lifespan_burst_score" in row

    # descending by risk_score
    scores = [row["risk_score"] for row in body]
    assert scores == sorted(scores, reverse=True)


def test_risk_scores_fan_out_weight_isolates_that_signal(client, db_paths):
    import pandas as pd

    from src.ingestion import sqlite_store

    # A pays 3 distinct counterparties; B and C each pay only 1.
    raw = pd.DataFrame(
        {
            "payer": ["A", "A", "A", "B", "C"],
            "beneficiary": ["X", "Y", "Z", "X", "X"],
            "amount": [10.0, 10.0, 10.0, 10.0, 10.0],
            "date": ["2023-01-01"] * 5,
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    client.post("/pipeline/run")

    response = client.get(
        "/risk/scores",
        params={
            "betweenness_weight": 0, "pagerank_weight": 0, "amount_dispersion_weight": 0,
            "pass_through_weight": 0, "fan_out_weight": 1, "lifespan_burst_weight": 0,
        },
    )
    assert response.status_code == 200
    by_account = {row["account"]: row["risk_score"] for row in response.json()}
    assert by_account["A"] == 1.0
    assert by_account["B"] < 1.0
    assert by_account["C"] < 1.0


def test_risk_scores_lifespan_burst_weight_isolates_that_signal(client, db_paths):
    import pandas as pd

    from src.ingestion import sqlite_store

    # X's 2 transactions land on the same day (dense burst); A's 3 span 5 months.
    raw = pd.DataFrame(
        {
            "payer": ["A", "A", "A", "B"],
            "beneficiary": ["X", "Y", "Z", "X"],
            "amount": [10.0, 10.0, 10.0, 10.0],
            "date": ["2023-01-01", "2023-01-02", "2023-06-01", "2023-01-01"],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    client.post("/pipeline/run")

    response = client.get(
        "/risk/scores",
        params={
            "betweenness_weight": 0, "pagerank_weight": 0, "amount_dispersion_weight": 0,
            "pass_through_weight": 0, "fan_out_weight": 0, "lifespan_burst_weight": 1,
        },
    )
    assert response.status_code == 200
    by_account = {row["account"]: row["risk_score"] for row in response.json()}
    assert by_account["X"] == 1.0
    assert by_account["A"] < by_account["X"]


def test_risk_scores_top_n_limits_results(client, seeded_temporal_data):
    client.post("/pipeline/run")
    response = client.get("/risk/scores", params={"top_n": 2})
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_risk_scores_zero_weight_on_everything_but_pass_through(client, seeded_temporal_data):
    client.post("/pipeline/run")
    response = client.get(
        "/risk/scores",
        params={
            "betweenness_weight": 0, "pagerank_weight": 0, "amount_dispersion_weight": 0,
            "fan_out_weight": 0, "lifespan_burst_weight": 0, "pass_through_weight": 1,
            "window": "M",
        },
    )
    assert response.status_code == 200
    by_account = {row["account"]: row["risk_score"] for row in response.json()}
    # B is flagged pass-through in January (1 of the 2 observed windows) -
    # pass_through_score is the raw flagged-window fraction, not rank-scaled.
    assert by_account["B"] == 0.5
    assert by_account["A"] == by_account["C"] == by_account["D"] == 0.0
