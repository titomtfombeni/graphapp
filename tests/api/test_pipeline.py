def test_run_pipeline_builds_tables(client, seeded_raw_data):
    response = client.post("/pipeline/run")
    assert response.status_code == 200

    body = response.json()
    assert body["raw_rows"] == len(seeded_raw_data)
    assert body["edge_rows"] > 0
    assert body["node_rows"] > 0
