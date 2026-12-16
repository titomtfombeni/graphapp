"""Thin FastAPI router for Third-Party Risk Management (TPRM) analytics."""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.dependencies import get_tprm_config
from src.api.schemas.corridors import CorridorRecord, corridor_records_from_frame
from src.api.schemas.data_quality import DataQualityIssueRecord, data_quality_records_from_issues
from src.api.schemas.kri import (
    KRIHistoryRecord,
    KRIScorecardResponse,
    KRISnapshotResponse,
    kri_history_records_from_frame,
    kri_scorecard_response,
)
from src.api.schemas.tprm import (
    CascadeImpactRecord,
    ConcentrationClusterRecord,
    FourthPartyCentralityRecord,
    TPRMDuplicateVendorRecord,
    TPRMGraphSummary,
    TPRMIncidentWindow,
    TPRMLifecycleWindow,
    TPRMPaymentWindow,
    TPRMPipelineRunResponse,
    TPRMRiskRecord,
    TPRMTemporalResponse,
    tprm_risk_records_from_frame,
)
from src.config import TPRMConfig
from src.graphs.loading import GraphNotBuiltError
from src.graphs.tprm import (
    concentration_clusters,
    fourth_party_centrality_table,
    load_tprm_graph_from_store,
)
from src.ingestion import sqlite_store
from src.ingestion.tprm_quality import run_tprm_quality_report
from src.ingestion.tprm_store import TPRMDataset, read_tprm_dataset
from src.models.kri import (
    KRICategory,
    persist_kri_snapshot,
    read_kri_history,
    summarize_rag_counts,
)
from src.models.risk_scoring import RiskWeights
from src.models.tprm_kri import build_tprm_kri_context, evaluate_tprm_kris
from src.models.tprm_risk import TPRMRiskContext, compute_tprm_risk_scores
from src.tprm_pipeline import TPRMPipeline
from src.transforms.tprm import (
    VALID_CORRIDOR_SLICES,
    cascade_impact_table,
    find_tprm_duplicate_vendors,
    tprm_temporal_summary,
    vendor_exposure_corridors,
)

router = APIRouter(prefix="/tprm", tags=["tprm"])


def _load_dataset(config: TPRMConfig) -> TPRMDataset:
    try:
        return read_tprm_dataset(config)
    except Exception as exc:
        raise GraphNotBuiltError(
            f"TPRM database not built at {config.db_url}. Run POST /tprm/pipeline/run first."
        ) from exc


@router.post("/pipeline/run", response_model=TPRMPipelineRunResponse)
def run_tprm_pipeline(config: TPRMConfig = Depends(get_tprm_config)) -> TPRMPipelineRunResponse:
    pipeline = TPRMPipeline(config)
    pipeline.run()
    assert pipeline.run_id is not None
    assert pipeline.dataset is not None
    assert pipeline.edge_table is not None
    assert pipeline.node_table is not None
    return TPRMPipelineRunResponse(
        run_id=pipeline.run_id,
        vendor_rows=len(pipeline.dataset.vendors),
        fourth_party_rows=len(pipeline.dataset.fourth_parties),
        edge_rows=len(pipeline.edge_table),
        node_rows=len(pipeline.node_table),
    )


@router.get("/graph/summary", response_model=TPRMGraphSummary)
def get_tprm_graph_summary(config: TPRMConfig = Depends(get_tprm_config)) -> TPRMGraphSummary:
    dataset = _load_dataset(config)
    graph = load_tprm_graph_from_store(config)
    clusters, _, modularity = concentration_clusters(graph, dataset.vendors, dataset.fourth_parties)
    return TPRMGraphSummary(
        vendor_count=len(dataset.vendors),
        fourth_party_count=len(dataset.fourth_parties),
        dependency_count=graph.number_of_edges(),
        total_exposure=float(dataset.vendors["exposure_amount"].sum()),
        total_expected_loss=float(dataset.vendors["expected_loss"].sum()),
        community_count=len(clusters),
        modularity=modularity,
    )


@router.get("/graph/centrality", response_model=List[FourthPartyCentralityRecord])
def get_fourth_party_centrality(
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[FourthPartyCentralityRecord]:
    dataset = _load_dataset(config)
    graph = load_tprm_graph_from_store(config)
    table = fourth_party_centrality_table(
        graph, dataset.fourth_parties, total_vendors=len(dataset.vendors)
    )
    return [FourthPartyCentralityRecord(**row) for row in table.to_dict(orient="records")]


@router.get("/cascade", response_model=List[CascadeImpactRecord])
def get_cascade_impact(
    top_n: Optional[int] = Query(None, ge=1),
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[CascadeImpactRecord]:
    dataset = _load_dataset(config)
    table = cascade_impact_table(dataset.dependencies, dataset.vendors, dataset.fourth_parties)
    if top_n is not None:
        table = table.head(top_n)
    return [CascadeImpactRecord(**row) for row in table.to_dict(orient="records")]


@router.get("/clusters", response_model=List[ConcentrationClusterRecord])
def get_concentration_clusters(
    resolution: float = Query(1.0, gt=0.0, le=5.0),
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[ConcentrationClusterRecord]:
    dataset = _load_dataset(config)
    graph = load_tprm_graph_from_store(config)
    clusters, _, _ = concentration_clusters(
        graph, dataset.vendors, dataset.fourth_parties, resolution=resolution
    )
    return [ConcentrationClusterRecord(**row) for row in clusters.to_dict(orient="records")]


@router.get("/risk/scores", response_model=List[TPRMRiskRecord])
def get_tprm_risk_scores(
    fourth_party_concentration_weight: float = Query(1.0, ge=0),
    financial_exposure_weight: float = Query(1.0, ge=0),
    incident_severity_weight: float = Query(1.0, ge=0),
    sla_degradation_weight: float = Query(1.0, ge=0),
    payment_distress_weight: float = Query(1.0, ge=0),
    governance_stress_weight: float = Query(1.0, ge=0),
    top_n: Optional[int] = Query(None, ge=1),
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[TPRMRiskRecord]:
    dataset = _load_dataset(config)
    graph = load_tprm_graph_from_store(config)
    fp_centrality = fourth_party_centrality_table(
        graph, dataset.fourth_parties, total_vendors=len(dataset.vendors)
    )
    context = TPRMRiskContext(
        vendors=dataset.vendors,
        fourth_parties=dataset.fourth_parties,
        dependencies=dataset.dependencies,
        fourth_party_centrality=fp_centrality,
        events=dataset.events,
        transactions=dataset.transactions,
        artifacts=dataset.artifacts,
        lifecycle_transitions=dataset.lifecycle_transitions,
    )
    weights = RiskWeights(
        weights={
            "fourth_party_concentration": fourth_party_concentration_weight,
            "financial_exposure": financial_exposure_weight,
            "incident_severity": incident_severity_weight,
            "sla_degradation": sla_degradation_weight,
            "payment_distress": payment_distress_weight,
            "governance_stress": governance_stress_weight,
        }
    )
    scores = compute_tprm_risk_scores(context, weights=weights)
    if top_n is not None:
        scores = scores.head(top_n)
    return tprm_risk_records_from_frame(scores)


@router.get("/corridors", response_model=List[CorridorRecord])
def get_tprm_corridors(
    slice_name: str = Query(
        "sector_to_fp_type",
        description=f"One of: {', '.join(sorted(VALID_CORRIDOR_SLICES))}",
    ),
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[CorridorRecord]:
    if slice_name not in VALID_CORRIDOR_SLICES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown slice_name '{slice_name}'. Valid: {sorted(VALID_CORRIDOR_SLICES)}",
        )
    try:
        edge_table = sqlite_store.read_table(
            config.db_url, config.edge_data_table, config.max_rows
        )
    except Exception as exc:
        raise GraphNotBuiltError(
            f"TPRM edge table not found in {config.db_url}. Run POST /tprm/pipeline/run first."
        ) from exc
    corridors = vendor_exposure_corridors(edge_table, slice_name=slice_name)
    return corridor_records_from_frame(corridors)


@router.get("/temporal", response_model=TPRMTemporalResponse)
def get_tprm_temporal(
    window: str = Query("Q", description="Pandas period alias: M, Q, or Y"),
    config: TPRMConfig = Depends(get_tprm_config),
) -> TPRMTemporalResponse:
    dataset = _load_dataset(config)
    summary = tprm_temporal_summary(
        dataset.events, dataset.transactions, dataset.lifecycle_transitions, window=window
    )
    return TPRMTemporalResponse(
        incidents=[
            TPRMIncidentWindow(**row) for row in summary["incidents"].to_dict(orient="records")
        ],
        payments=[
            TPRMPaymentWindow(**row) for row in summary["payments"].to_dict(orient="records")
        ],
        lifecycle=[
            TPRMLifecycleWindow(**row) for row in summary["lifecycle"].to_dict(orient="records")
        ],
    )


@router.get("/entities/duplicates", response_model=List[TPRMDuplicateVendorRecord])
def get_tprm_duplicate_vendors(
    threshold: float = Query(85.0, ge=50.0, le=100.0),
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[TPRMDuplicateVendorRecord]:
    dataset = _load_dataset(config)
    duplicates = find_tprm_duplicate_vendors(dataset.vendors, threshold=threshold)
    return [TPRMDuplicateVendorRecord(**row) for row in duplicates.to_dict(orient="records")]


@router.get("/data-quality", response_model=List[DataQualityIssueRecord])
def get_tprm_data_quality(
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[DataQualityIssueRecord]:
    dataset = _load_dataset(config)
    issues = run_tprm_quality_report(dataset)
    return data_quality_records_from_issues(issues)


@router.get("/kri", response_model=KRIScorecardResponse)
def get_tprm_kris(
    window: str = Query("Q", description="Pandas period alias for temporal summaries"),
    category: Optional[KRICategory] = Query(
        None, description="Optional filter: 'leading' or 'diagnostic'"
    ),
    config: TPRMConfig = Depends(get_tprm_config),
) -> KRIScorecardResponse:
    _load_dataset(config)
    context = build_tprm_kri_context(config, window=window)
    results = evaluate_tprm_kris(context, category=category)
    return kri_scorecard_response("tprm", results)


@router.post("/kri/snapshot", response_model=KRISnapshotResponse)
def snapshot_tprm_kris(
    window: str = Query("Q"),
    config: TPRMConfig = Depends(get_tprm_config),
) -> KRISnapshotResponse:
    _load_dataset(config)
    context = build_tprm_kri_context(config, window=window)
    results = evaluate_tprm_kris(context)
    evaluated_at = persist_kri_snapshot(results, config.db_url, config.kri_history_table)
    return KRISnapshotResponse(
        domain="tprm",
        evaluated_at=evaluated_at,
        recorded_count=len(results),
        summary_counts=summarize_rag_counts(results),
    )


@router.get("/kri/history", response_model=List[KRIHistoryRecord])
def get_tprm_kri_history(
    limit: int = Query(200, ge=1, le=5000),
    config: TPRMConfig = Depends(get_tprm_config),
) -> List[KRIHistoryRecord]:
    history = read_kri_history(config.db_url, config.kri_history_table, limit=limit)
    return kri_history_records_from_frame(history)
