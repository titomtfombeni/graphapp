def test_run_pipeline_builds_tables(client, seeded_raw_data):
    response = client.post("/pipeline/run")
    assert response.status_code == 200

    body = response.json()
    assert body["run_id"] is not None
    assert body["raw_rows"] == len(seeded_raw_data)
    assert body["edge_rows"] > 0
    assert body["node_rows"] > 0


def test_pipeline_runs_empty_before_any_run(client):
    response = client.get("/pipeline/runs")
    assert response.status_code == 200
    assert response.json() == []


def test_pipeline_runs_lists_history_after_running(client, seeded_raw_data):
    run_response = client.post("/pipeline/run")
    run_id = run_response.json()["run_id"]

    runs_response = client.get("/pipeline/runs")
    assert runs_response.status_code == 200

    runs = runs_response.json()
    assert len(runs) == 1
    assert runs[0]["run_id"] == run_id
    assert runs[0]["raw_rows"] == len(seeded_raw_data)
