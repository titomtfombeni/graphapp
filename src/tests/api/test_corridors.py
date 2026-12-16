def test_corridor_summary_aggregates_by_jurisdiction_pair(client, seeded_corridor_data):
    response = client.get("/corridors/summary")
    assert response.status_code == 200

    body = response.json()
    corridors = {(row["source_region"], row["target_region"]): row for row in body}
    assert corridors[("GB", "GB")]["total"] == 100.0
    assert corridors[("GB", "TR")]["total"] == 50.0
    assert corridors[("AZ", "GB")]["total"] == 20.0

    # sorted by total descending
    totals = [row["total"] for row in body]
    assert totals == sorted(totals, reverse=True)


def test_corridor_summary_top_n_limits_results(client, seeded_corridor_data):
    response = client.get("/corridors/summary", params={"top_n": 1})
    assert response.status_code == 200
    assert len(response.json()) == 1


def test_corridor_summary_does_not_require_pipeline_run(client, seeded_corridor_data):
    # reads raw transactions directly, not the pipeline's edge/node tables.
    response = client.get("/corridors/summary")
    assert response.status_code == 200
