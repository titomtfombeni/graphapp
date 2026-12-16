"""Tests for the formal KRI registry, thresholds, RAG evaluation, persistence, and UI."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_db_paths, get_model_params, get_tprm_config
from src.api.main import app
from src.config import DATA_DIR, DBPaths, ModelParams, TPRMConfig
from src.models.aml_kri import DEFAULT_AML_KRIS, build_aml_kri_context, evaluate_aml_kris
from src.models.kri import (
    KRIThreshold,
    format_kri_value,
    persist_kri_snapshot,
    read_kri_history,
    summarize_rag_counts,
)
from src.models.tprm_kri import DEFAULT_TPRM_KRIS, build_tprm_kri_context, evaluate_tprm_kris
from src.tprm_pipeline import TPRMPipeline
from src.viz.components.kri_scorecard import render_kri_scorecard_body
from src.viz.kri_section import AML_KRI_SECTION
from src.viz.sections import SECTIONS
from src.viz.tprm.sections import TPRM_SECTIONS


def test_kri_threshold_validation_and_rag_evaluation():
    hi = KRIThreshold(amber=0.10, red=0.25, direction="higher_is_worse")
    assert hi.evaluate(0.05) == "GREEN"
    assert hi.evaluate(0.10) == "AMBER"
    assert hi.evaluate(0.25) == "RED"

    lo = KRIThreshold(amber=0.95, red=0.90, direction="lower_is_worse")
    assert lo.evaluate(0.99) == "GREEN"
    assert lo.evaluate(0.95) == "AMBER"
    assert lo.evaluate(0.89) == "RED"

    with pytest.raises(ValueError):
        KRIThreshold(amber=0.30, red=0.20, direction="higher_is_worse")
    with pytest.raises(ValueError):
        KRIThreshold(amber=0.80, red=0.90, direction="lower_is_worse")


def test_format_kri_value():
    assert format_kri_value(0.208, "%") == "20.8%"
    assert format_kri_value(4.0, "count") == "4"
    assert format_kri_value(287_000_000.0, "ZAR") == "R287.0M"
    assert format_kri_value(1_500_000_000.0, "USD") == "$1.50B"
    assert format_kri_value(0.425, "ratio") == "0.425"


def test_tprm_kris_evaluate_override_and_persist(tmp_path: Path):
    config = TPRMConfig(
        data_dir=DATA_DIR / "tprm_data",
        db_dir=tmp_path,
        db_filename="kri_tprm_test.db",
    )
    TPRMPipeline(config).run()
    context = build_tprm_kri_context(config, window="Q")
    results = evaluate_tprm_kris(context)

    assert len(results) == len(DEFAULT_TPRM_KRIS) == 10
    assert len([r for r in results if r.category == "leading"]) == 5
    assert len([r for r in results if r.category == "diagnostic"]) == 5

    # Threshold override works cleanly
    strict = evaluate_tprm_kris(
        context,
        thresholds={"tprm_subtier_blindspot": KRIThreshold(amber=0.001, red=0.005)},
        category="diagnostic",
    )
    blindspot = next(r for r in strict if r.kri_id == "tprm_subtier_blindspot")
    assert blindspot.rag_status == "RED"

    # Persistence round-trip
    persist_kri_snapshot(results, config.db_url, config.kri_history_table, run_id="test_run")
    history = read_kri_history(config.db_url, config.kri_history_table)
    assert len(history) == 10
    assert set(history["domain"]) == {"tprm"}


def test_aml_kris_evaluate_against_shipped_db():
    db_paths = DBPaths()
    if not db_paths.db_url.exists():
        pytest.skip("Shipped AML network.db not present")
    context = build_aml_kri_context(db_paths, ModelParams(), window="M")
    results = evaluate_aml_kris(context)

    assert len(results) == len(DEFAULT_AML_KRIS) == 10
    assert len([r for r in results if r.category == "leading"]) == 5
    assert len([r for r in results if r.category == "diagnostic"]) == 5
    counts = summarize_rag_counts(results)
    assert sum(counts.values()) == 10


def test_kri_api_endpoints_for_tprm_and_aml(tmp_path: Path):
    tprm_cfg = TPRMConfig(
        data_dir=DATA_DIR / "tprm_data",
        db_dir=tmp_path,
        db_filename="api_kri_tprm.db",
    )
    TPRMPipeline(tprm_cfg).run()

    app.dependency_overrides[get_tprm_config] = lambda: tprm_cfg
    try:
        client = TestClient(app)

        # TPRM KRI scorecard + category filter + snapshot + history
        res = client.get("/tprm/kri")
        assert res.status_code == 200
        body = res.json()
        assert body["domain"] == "tprm"
        assert len(body["kris"]) == 10

        leading_only = client.get("/tprm/kri", params={"category": "leading"}).json()
        assert len(leading_only["kris"]) == 5
        assert all(k["category"] == "leading" for k in leading_only["kris"])

        snap = client.post("/tprm/kri/snapshot")
        assert snap.status_code == 200
        assert snap.json()["recorded_count"] == 10

        hist = client.get("/tprm/kri/history")
        assert hist.status_code == 200
        assert len(hist.json()) == 10

        # AML KRI scorecard (if shipped network.db is present)
        if DBPaths().db_url.exists():
            aml_db = DBPaths(kri_history_table="kri_history")
            app.dependency_overrides[get_db_paths] = lambda: aml_db
            app.dependency_overrides[get_model_params] = lambda: ModelParams()
            aml_res = client.get("/kri")
            assert aml_res.status_code == 200
            aml_body = aml_res.json()
            assert aml_body["domain"] == "aml"
            assert len(aml_body["kris"]) == 10
    finally:
        app.dependency_overrides.pop(get_tprm_config, None)
        app.dependency_overrides.pop(get_db_paths, None)
        app.dependency_overrides.pop(get_model_params, None)


def test_kri_scorecard_ui_and_unique_store_ids():
    badges_empty, body_empty = render_kri_scorecard_body([])
    assert len(badges_empty) == 1
    assert body_empty is not None

    sample_items = [
        {
            "kri_id": "k1",
            "name": "Test Leading KRI",
            "category": "leading",
            "formatted_value": "25.0%",
            "formatted_thresholds": "Amber >= 15.0% | Red >= 25.0%",
            "rag_status": "RED",
            "owner": "Head of TPRM",
            "top_drivers": ["Vendor A", "Vendor B"],
        },
        {
            "kri_id": "k2",
            "name": "Test Diagnostic KRI",
            "category": "diagnostic",
            "formatted_value": "2.0%",
            "formatted_thresholds": "Amber >= 5.0% | Red >= 10.0%",
            "rag_status": "GREEN",
            "owner": "MLRO",
            "top_drivers": [],
        },
    ]
    badges, body = render_kri_scorecard_body(sample_items)
    assert len(badges) == 3
    assert body is not None

    all_sections = [AML_KRI_SECTION, *SECTIONS, *TPRM_SECTIONS]
    store_ids = [s.id for sec in all_sections for s in sec.build_stores()]
    assert len(store_ids) == len(set(store_ids))
