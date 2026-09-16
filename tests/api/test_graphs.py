def test_graph_endpoints_require_pipeline_output(client, seeded_raw_data):
    client.post("/pipeline/run")

    # 5 raw rows over (payer, beneficiary) pairs {A,B},{A,C},{B,A},{B,C},{C,A}
    # collapse to 3 distinct undirected edges: A-B, A-C, B-C.
    unique_undirected_edges = {
        frozenset((row["payer"], row["beneficiary"]))
        for row in seeded_raw_data.to_dict(orient="records")
    }

    summary = client.get("/graph/summary")
    assert summary.status_code == 200
    assert summary.json()["node_count"] == 3
    assert summary.json()["edge_count"] == len(unique_undirected_edges)

    basic = client.get("/graph/centrality")
    assert basic.status_code == 200
    assert basic.json()[0]["degree_centrality"] is None

    extended = client.get("/graph/centrality", params={"extended": True})
    assert extended.status_code == 200
    assert extended.json()[0]["page_rank"] is not None

    flags = client.get("/graph/degree-flags", params={"threshold": 2})
    assert flags.status_code == 200
    assert any(row["above_threshold"] for row in flags.json())

    top = client.get("/graph/top/A", params={"top_n": 2, "top_m": 2})
    assert top.status_code == 200
    assert isinstance(top.json(), list)

    communities = client.get("/graph/communities")
    assert communities.status_code == 200
    assert {row["node"] for row in communities.json()} == {"A", "B", "C"}

    community_summary = client.get("/graph/communities/summary")
    assert community_summary.status_code == 200
    assert community_summary.json()["community_count"] >= 1


def test_graph_summary_without_pipeline_run_is_a_clear_error(client):
    response = client.get("/graph/summary")
    assert response.status_code == 404
    assert "pipeline" in response.json()["detail"].lower()
