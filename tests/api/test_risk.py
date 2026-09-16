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

    # descending by risk_score
    scores = [row["risk_score"] for row in body]
    assert scores == sorted(scores, reverse=True)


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
            "pass_through_weight": 1, "window": "M",
        },
    )
    assert response.status_code == 200
    by_account = {row["account"]: row["risk_score"] for row in response.json()}
    # B is flagged pass-through in January (1 of the 2 observed windows) -
    # pass_through_score is the raw flagged-window fraction, not rank-scaled.
    assert by_account["B"] == 0.5
    assert by_account["A"] == by_account["C"] == by_account["D"] == 0.0
