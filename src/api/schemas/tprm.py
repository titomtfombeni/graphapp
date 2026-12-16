"""Pydantic response schemas for Third-Party Risk Management (TPRM) API routes."""

from typing import Dict, List

import pandas as pd
from pydantic import BaseModel


class TPRMPipelineRunResponse(BaseModel):
    run_id: str
    vendor_rows: int
    fourth_party_rows: int
    edge_rows: int
    node_rows: int


class TPRMGraphSummary(BaseModel):
    vendor_count: int
    fourth_party_count: int
    dependency_count: int
    total_exposure: float
    total_expected_loss: float
    community_count: int
    modularity: float


class FourthPartyCentralityRecord(BaseModel):
    fourth_party_id: str
    legal_name: str
    type: str
    criticality: str
    dependent_vendor_count: int
    degree_centrality: float
    betweenness_centrality: float
    pagerank: float
    eigenvector_centrality: float


class CascadeImpactRecord(BaseModel):
    fourth_party_id: str
    legal_name: str
    type: str
    criticality: str
    dependent_vendor_count: int
    dependent_vendor_pct: float
    critical_vendor_count: int
    blast_radius_exposure: float
    blast_radius_expected_loss: float


class ConcentrationClusterRecord(BaseModel):
    cluster_id: int
    vendor_count: int
    fourth_party_count: int
    shared_fourth_parties: str
    combined_exposure: float
    combined_expected_loss: float
    top_sector: str


class TPRMRiskRecord(BaseModel):
    vendor_id: str
    legal_name: str
    sector: str
    criticality: str
    state: str
    exposure_amount: float
    risk_score: float
    signals: Dict[str, float]


class TPRMIncidentWindow(BaseModel):
    window: str
    event_count: int
    avg_severity: float
    total_impact_zar: float


class TPRMPaymentWindow(BaseModel):
    window: str
    tx_count: int
    total_amount_zar: float
    overdue_rate: float
    disputed_rate: float


class TPRMLifecycleWindow(BaseModel):
    window: str
    Stable: int
    Monitored: int
    Stressed: int
    Terminal: int


class TPRMTemporalResponse(BaseModel):
    incidents: List[TPRMIncidentWindow]
    payments: List[TPRMPaymentWindow]
    lifecycle: List[TPRMLifecycleWindow]


class TPRMDuplicateVendorRecord(BaseModel):
    cluster_id: int
    match_type: str
    vendor_id: str
    legal_name: str
    canonical_name: str
    sector: str
    country: str
    exposure_amount: float
    cluster_size: int


def tprm_risk_records_from_frame(frame: pd.DataFrame) -> List[TPRMRiskRecord]:
    signal_cols = [col for col in frame.columns if col.endswith("_score") and col != "risk_score"]
    return [
        TPRMRiskRecord(
            vendor_id=str(row["vendor_id"]),
            legal_name=str(row["legal_name"]),
            sector=str(row["sector"]),
            criticality=str(row["criticality"]),
            state=str(row["state"]),
            exposure_amount=float(row["exposure_amount"]),
            risk_score=float(row["risk_score"]),
            signals={col.removesuffix("_score"): float(row[col]) for col in signal_cols},
        )
        for row in frame.to_dict(orient="records")
    ]
