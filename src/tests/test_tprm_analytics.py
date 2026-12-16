"""Unit and integration tests for TPRM ingestion, transforms, graph, risk, and pipeline."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import DATA_DIR, TPRMConfig
from src.graphs.loading import GraphNotBuiltError
from src.graphs.tprm import (
    build_tprm_graph,
    concentration_clusters,
    fourth_party_centrality_table,
    load_tprm_graph_from_store,
)
from src.ingestion.tprm_quality import run_tprm_quality_report
from src.ingestion.tprm_store import TPRMDataset, load_tprm_csvs, read_tprm_dataset
from src.models.risk_scoring import RiskWeights
from src.models.tprm_risk import TPRMRiskContext, compute_tprm_risk_scores
from src.tprm_pipeline import TPRMPipeline
from src.transforms.tprm import (
    build_tprm_edge_table,
    build_tprm_node_table,
    cascade_impact_table,
    find_tprm_duplicate_vendors,
    tprm_temporal_summary,
    vendor_exposure_corridors,
)


def _sample_dataset() -> TPRMDataset:
    vendors = pd.DataFrame(
        [
            {
                "vendor_id": "v1",
                "legal_name": "Acme Cloud Ltd",
                "sector": "Technology",
                "service_category": "Cloud",
                "country": "ZA",
                "state": "Stressed",
                "risk_level": "High",
                "criticality": "High",
                "is_adversarial": False,
                "onboarding_date": "2023-01-01",
                "inherent_risk_score": 70.0,
                "residual_risk_score": 65.0,
                "exposure_amount": 5_000_000.0,
                "sla_uptime": 0.94,
                "sla_response_ms": 450,
                "sla_last_breach": "2026-01-10",
                "is_compliant": False,
                "regulator": "DPA",
                "expiry_date": "2027-01-01",
                "last_audit": "2025-12-01",
                "expected_loss": 400_000.0,
            },
            {
                "vendor_id": "v2",
                "legal_name": "Acme Cloud Ltd",
                "sector": "FinancialServices",
                "service_category": "Payments",
                "country": "GB",
                "state": "Stable",
                "risk_level": "Low",
                "criticality": "Low",
                "is_adversarial": False,
                "onboarding_date": "2022-05-01",
                "inherent_risk_score": 20.0,
                "residual_risk_score": 15.0,
                "exposure_amount": 1_000_000.0,
                "sla_uptime": 0.999,
                "sla_response_ms": 100,
                "sla_last_breach": None,
                "is_compliant": True,
                "regulator": None,
                "expiry_date": "2027-06-01",
                "last_audit": "2026-01-01",
                "expected_loss": 50_000.0,
            },
            {
                "vendor_id": "v3",
                "legal_name": "Beta Logistics Inc",
                "sector": "Logistics",
                "service_category": "Fleet",
                "country": "US",
                "state": "Monitored",
                "risk_level": "Medium",
                "criticality": "Medium",
                "is_adversarial": False,
                "onboarding_date": "2024-02-01",
                "inherent_risk_score": 40.0,
                "residual_risk_score": 35.0,
                "exposure_amount": 2_000_000.0,
                "sla_uptime": 0.98,
                "sla_response_ms": 220,
                "sla_last_breach": None,
                "is_compliant": True,
                "regulator": "FSCA",
                "expiry_date": "2027-03-01",
                "last_audit": "2026-02-01",
                "expected_loss": 120_000.0,
            },
        ]
    )
    fourth_parties = pd.DataFrame(
        [
            {
                "fourth_party_id": "fp1",
                "legal_name": "MegaCloud Core",
                "type": "Cloud Provider",
                "criticality": "Critical",
            },
            {
                "fourth_party_id": "fp2",
                "legal_name": "North DC",
                "type": "Data Center",
                "criticality": "Medium",
            },
        ]
    )
    dependencies = pd.DataFrame(
        [
            {"vendor_id": "v1", "fourth_party_id": "fp1"},
            {"vendor_id": "v2", "fourth_party_id": "fp1"},
            {"vendor_id": "v1", "fourth_party_id": "fp2"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "event_id": "e1",
                "vendor_id": "v1",
                "event_type": "Cyber Incident",
                "severity_score": 85.0,
                "impact_zar": 350_000.0,
                "timestamp": "2026-01-15 10:00:00",
                "description": "Breach",
            }
        ]
    )
    transactions = pd.DataFrame(
        [
            {
                "transaction_id": "t1",
                "vendor_id": "v1",
                "timestamp": "2026-01-10 00:00:00",
                "due_date": "2026-02-10 00:00:00",
                "paid_date": None,
                "amount_zar": 200_000.0,
                "transaction_type": "Invoice Payment",
                "status": "Disputed",
                "description": "Disputed invoice",
            },
            {
                "transaction_id": "t2",
                "vendor_id": "v2",
                "timestamp": "2026-01-12 00:00:00",
                "due_date": "2026-02-12 00:00:00",
                "paid_date": "2026-02-01 00:00:00",
                "amount_zar": 100_000.0,
                "transaction_type": "Retainer",
                "status": "Paid",
                "description": "Paid",
            },
        ]
    )
    artifacts = pd.DataFrame(
        [
            {
                "artifact_id": "a1",
                "vendor_id": "v1",
                "artifact_type": "Audit Finding",
                "content": "Lack of MFA",
                "timestamp": "2026-01-20 00:00:00",
                "metadata": "{}",
            }
        ]
    )
    lifecycle = pd.DataFrame(
        [
            {
                "vendor_id": "v1",
                "state": "Stressed",
                "timestamp": "2026-01-05 00:00:00",
                "reason": "Transition",
            },
            {
                "vendor_id": "v2",
                "state": "Stable",
                "timestamp": "2026-01-05 00:00:00",
                "reason": "Transition",
            },
        ]
    )
    return TPRMDataset(
        vendors=vendors,
        fourth_parties=fourth_parties,
        dependencies=dependencies,
        transactions=transactions,
        events=events,
        artifacts=artifacts,
        lifecycle_transitions=lifecycle,
    )


def test_cascade_impact_and_graph_centrality():
    ds = _sample_dataset()
    edges = build_tprm_edge_table(ds.dependencies, ds.vendors, ds.fourth_parties)
    nodes = build_tprm_node_table(
        ds.vendors, ds.fourth_parties, ds.dependencies, ds.events, ds.transactions
    )
    graph = build_tprm_graph(edges, nodes)

    assert graph.number_of_nodes() == 5
    assert graph.number_of_edges() == 3

    cascade = cascade_impact_table(ds.dependencies, ds.vendors, ds.fourth_parties)
    top_fp = cascade.iloc[0]
    assert top_fp["fourth_party_id"] == "fp1"
    assert top_fp["dependent_vendor_count"] == 2
    assert top_fp["blast_radius_exposure"] == pytest.approx(6_000_000.0)
    assert top_fp["critical_vendor_count"] == 1

    fp_cent = fourth_party_centrality_table(graph, ds.fourth_parties, total_vendors=len(ds.vendors))
    assert fp_cent.iloc[0]["fourth_party_id"] == "fp1"
    assert fp_cent.iloc[0]["degree_centrality"] == pytest.approx(2 / 3)

    clusters, assignment, _ = concentration_clusters(graph, ds.vendors, ds.fourth_parties)
    assert not clusters.empty
    assert "v1" in assignment
    assert "v3" not in assignment  # isolated unmapped vendor


def test_tprm_risk_scoring_surfaces_high_risk_vendor_and_decomposes():
    ds = _sample_dataset()
    edges = build_tprm_edge_table(ds.dependencies, ds.vendors, ds.fourth_parties)
    nodes = build_tprm_node_table(
        ds.vendors, ds.fourth_parties, ds.dependencies, ds.events, ds.transactions
    )
    graph = build_tprm_graph(edges, nodes)
    fp_cent = fourth_party_centrality_table(graph, ds.fourth_parties, total_vendors=len(ds.vendors))

    context = TPRMRiskContext(
        vendors=ds.vendors,
        fourth_parties=ds.fourth_parties,
        dependencies=ds.dependencies,
        fourth_party_centrality=fp_cent,
        events=ds.events,
        transactions=ds.transactions,
        artifacts=ds.artifacts,
        lifecycle_transitions=ds.lifecycle_transitions,
    )
    scores = compute_tprm_risk_scores(context)
    assert scores.iloc[0]["vendor_id"] == "v1"
    assert scores.iloc[0]["risk_score"] > scores.iloc[-1]["risk_score"]

    expected_signal_cols = {
        "fourth_party_concentration_score",
        "financial_exposure_score",
        "incident_severity_score",
        "sla_degradation_score",
        "payment_distress_score",
        "governance_stress_score",
    }
    assert expected_signal_cols.issubset(scores.columns)

    # Zero total weight fails loudly
    zero_weights = RiskWeights(
        weights={col.removesuffix("_score"): 0.0 for col in expected_signal_cols}
    )
    with pytest.raises(ValueError):
        compute_tprm_risk_scores(context, weights=zero_weights)


def test_corridors_temporal_duplicates_and_quality():
    ds = _sample_dataset()
    edges = build_tprm_edge_table(ds.dependencies, ds.vendors, ds.fourth_parties)
    corridors = vendor_exposure_corridors(edges, slice_name="sector_to_fp_type")
    assert not corridors.empty
    assert corridors["total"].sum() == pytest.approx(11_000_000.0)

    with pytest.raises(ValueError):
        vendor_exposure_corridors(edges, slice_name="invalid_slice")

    temporal = tprm_temporal_summary(
        ds.events, ds.transactions, ds.lifecycle_transitions, window="Q"
    )
    assert len(temporal["incidents"]) == 1
    assert len(temporal["payments"]) == 1
    assert temporal["payments"].iloc[0]["disputed_rate"] == pytest.approx(0.5)
    assert temporal["lifecycle"].iloc[0]["Stressed"] == 1

    dups = find_tprm_duplicate_vendors(ds.vendors, threshold=85.0)
    assert len(dups) == 2
    assert set(dups["vendor_id"]) == {"v1", "v2"}
    assert set(dups["match_type"]) == {"exact_name"}

    issues = {i.check_name: i for i in run_tprm_quality_report(ds)}
    assert issues["duplicate_vendor_legal_names"].affected_rows == 2
    assert issues["vendors_without_fourth_party_mapping"].affected_rows == 1
    assert issues["non_compliant_vendors"].affected_rows == 1
    assert issues["distressed_transactions"].affected_rows == 1
    assert issues["orphan_dependencies"].affected_rows == 0


def test_tprm_pipeline_persists_and_loads_graph(tmp_path: Path):
    ds = _sample_dataset()
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    ds.vendors.to_csv(csv_dir / "vendors.csv", index=False)
    ds.fourth_parties.to_csv(csv_dir / "fourth_parties.csv", index=False)
    ds.dependencies.to_csv(csv_dir / "dependencies.csv", index=False)
    ds.transactions.to_csv(csv_dir / "transactions.csv", index=False)
    ds.events.to_csv(csv_dir / "events.csv", index=False)
    ds.artifacts.to_csv(csv_dir / "artifacts.csv", index=False)
    ds.lifecycle_transitions.to_csv(csv_dir / "lifecycle_transitions.csv", index=False)

    config = TPRMConfig(data_dir=csv_dir, db_dir=tmp_path, db_filename="test_tprm.db")
    with pytest.raises(GraphNotBuiltError):
        load_tprm_graph_from_store(config)

    pipeline = TPRMPipeline(config)
    pipeline.run()
    assert pipeline.stages.complete
    assert pipeline.run_id is not None

    graph = load_tprm_graph_from_store(config)
    assert graph.number_of_nodes() == 5
    assert graph.number_of_edges() == 3

    reloaded = read_tprm_dataset(config)
    assert len(reloaded.vendors) == 3
    assert len(reloaded.fourth_parties) == 2


def test_cascade_matches_shipped_tprm_reference_csv():
    tprm_dir = DATA_DIR / "tprm_data"
    if not (tprm_dir / "cascade_impact.csv").exists():
        pytest.skip("Shipped tprm_data reference CSV not present")

    ds = load_tprm_csvs(tprm_dir)
    computed = cascade_impact_table(ds.dependencies, ds.vendors, ds.fourth_parties)
    reference = pd.read_csv(tprm_dir / "cascade_impact.csv")

    merged = reference.merge(computed, on="fourth_party_id", suffixes=("_ref", "_calc"))
    assert len(merged) == len(reference)
    assert (merged["dependent_vendor_count_ref"] == merged["dependent_vendor_count_calc"]).all()
    assert (
        (merged["blast_radius_exposure_ref"] - merged["blast_radius_exposure_calc"]).abs().max()
        < 1e-4
    )
