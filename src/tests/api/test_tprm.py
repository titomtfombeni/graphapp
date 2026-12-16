"""FastAPI integration tests for /tprm/* endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_tprm_config
from src.api.main import app
from src.config import DATA_DIR, TPRMConfig


@pytest.fixture
def tprm_client(tmp_path: Path):
    config = TPRMConfig(
        data_dir=DATA_DIR / "tprm_data",
        db_dir=tmp_path,
        db_filename="api_tprm_test.db",
    )
    app.dependency_overrides[get_tprm_config] = lambda: config
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_tprm_config, None)


def test_tprm_endpoints_end_to_end(tprm_client: TestClient):
    # Before pipeline runs, read routes return 404 via GraphNotBuiltError handler
    res = tprm_client.get("/tprm/graph/summary")
    assert res.status_code == 404

    # Run pipeline
    run_res = tprm_client.post("/tprm/pipeline/run")
    assert run_res.status_code == 200
    body = run_res.json()
    assert body["vendor_rows"] == 250
    assert body["fourth_party_rows"] == 25
    assert body["edge_rows"] == 1013

    # Summary
    summary = tprm_client.get("/tprm/graph/summary").json()
    assert summary["vendor_count"] == 250
    assert summary["fourth_party_count"] == 25
    assert summary["dependency_count"] == 1013
    assert summary["community_count"] >= 1

    # Centrality & Cascade
    centrality = tprm_client.get("/tprm/graph/centrality").json()
    assert len(centrality) == 25

    cascade = tprm_client.get("/tprm/cascade", params={"top_n": 5}).json()
    assert len(cascade) == 5
    assert cascade[0]["blast_radius_exposure"] >= cascade[1]["blast_radius_exposure"]

    # Clusters
    clusters = tprm_client.get("/tprm/clusters").json()
    assert len(clusters) >= 1

    # Risk scores with custom weights
    risks = tprm_client.get(
        "/tprm/risk/scores",
        params={"top_n": 10, "fourth_party_concentration_weight": 2.0},
    ).json()
    assert len(risks) == 10
    assert "fourth_party_concentration" in risks[0]["signals"]
    assert risks[0]["risk_score"] >= risks[1]["risk_score"]

    # Corridors valid & invalid slice
    corridors = tprm_client.get(
        "/tprm/corridors", params={"slice_name": "sector_to_fp_type"}
    ).json()
    assert len(corridors) > 0
    bad_corridor = tprm_client.get("/tprm/corridors", params={"slice_name": "nope"})
    assert bad_corridor.status_code == 422

    # Temporal
    temporal = tprm_client.get("/tprm/temporal", params={"window": "Q"}).json()
    assert len(temporal["incidents"]) > 0
    assert len(temporal["payments"]) > 0
    assert len(temporal["lifecycle"]) > 0

    # Duplicate vendor names & Data quality
    dups = tprm_client.get("/tprm/entities/duplicates", params={"threshold": 85.0}).json()
    assert len(dups) >= 8

    quality = tprm_client.get("/tprm/data-quality").json()
    assert len(quality) >= 5
