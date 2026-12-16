"""Feature extraction and bipartite graph tensorization for GNN experiments.

Converts raw TPRM operational tables into standardized numpy feature matrices
and integer edge indices. Keeps all preprocessing deterministic and pure so
the exact same representation feeds tabular baselines, pure-PyTorch GNNs, and
PyTorch Geometric ``HeteroData`` loaders.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.ingestion.tprm_store import TPRMDataset


@dataclass
class BipartiteGraphData:
    """Standardised in-memory representation of the Vendor <-> Fourth-Party graph."""

    vendor_ids: List[str]
    vendor_names: Dict[str, str]
    fourth_party_ids: List[str]
    fourth_party_names: Dict[str, str]
    vendor_to_idx: Dict[str, int]
    fp_to_idx: Dict[str, int]
    vendor_features: np.ndarray  # shape: (N_v, F_v), float32
    fp_features: np.ndarray  # shape: (N_fp, F_fp), float32
    vendor_feature_names: List[str]
    fp_feature_names: List[str]
    edges: np.ndarray  # shape: (E, 2), int64 columns [vendor_idx, fp_idx]

    @property
    def num_vendors(self) -> int:
        return len(self.vendor_ids)

    @property
    def num_fourth_parties(self) -> int:
        return len(self.fourth_party_ids)

    @property
    def num_edges(self) -> int:
        return int(len(self.edges))

    def unmapped_vendor_indices(self) -> List[int]:
        """Indices of vendors with zero observed fourth-party dependencies."""
        mapped = set(self.edges[:, 0].tolist()) if len(self.edges) else set()
        return [i for i in range(self.num_vendors) if i not in mapped]

    def to_pyg_heterodata(self, train_edges: np.ndarray | None = None) -> Any:
        """Convert to ``torch_geometric.data.HeteroData`` when PyG is installed.

        Pass ``train_edges`` (rather than all edges) during training/evaluation so
        message passing never leaks validation or test links.
        """
        try:
            import torch
            from torch_geometric.data import HeteroData
        except ImportError as exc:
            raise ImportError(
                "PyTorch Geometric is not installed. Install optional GNN extras via: "
                "pip install -e '.[gnn]' (or pip install torch-geometric)."
            ) from exc

        active_edges = self.edges if train_edges is None else train_edges
        edge_index = torch.tensor(active_edges.T, dtype=torch.long)
        rev_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)

        data = HeteroData()
        data["vendor"].x = torch.tensor(self.vendor_features, dtype=torch.float32)
        data["fourth_party"].x = torch.tensor(self.fp_features, dtype=torch.float32)
        data["vendor", "depends_on", "fourth_party"].edge_index = edge_index
        data["fourth_party", "supports", "vendor"].edge_index = rev_edge_index
        return data


def _standardize(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return ((matrix - mean) / std).astype(np.float32)


def _encode_numeric_and_categorical(
    frame: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    log1p_cols: Tuple[str, ...] = (),
) -> Tuple[np.ndarray, List[str]]:
    parts: List[np.ndarray] = []
    names: List[str] = []

    if numeric_cols:
        num_df = frame[numeric_cols].copy()
        for col in numeric_cols:
            vals = pd.to_numeric(num_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if col in log1p_cols:
                vals = np.log1p(np.maximum(vals, 0.0))
            num_df[col] = vals
        parts.append(_standardize(num_df.to_numpy(dtype=np.float32)))
        names.extend(numeric_cols)

    if categorical_cols:
        dummies = pd.get_dummies(
            frame[categorical_cols].fillna("UNKNOWN").astype(str),
            prefix=categorical_cols,
            dtype=np.float32,
        )
        parts.append(dummies.to_numpy(dtype=np.float32))
        names.extend(list(dummies.columns))

    if not parts:
        return np.zeros((len(frame), 1), dtype=np.float32), ["bias"]
    return np.hstack(parts).astype(np.float32), names


def build_tprm_bipartite_data(dataset: TPRMDataset) -> BipartiteGraphData:
    """Build standardized vendor and fourth-party feature tensors + edge index from TPRM data.

    Carefully excludes any dependency-derived features from node feature vectors so
    link-prediction models are evaluated cleanly without target leakage.
    """
    vendors = dataset.vendors.reset_index(drop=True).copy()
    fps = dataset.fourth_parties.reset_index(drop=True).copy()

    # Aggregate operational signals per vendor (independent of dependencies)
    if not dataset.events.empty:
        ev_agg = dataset.events.groupby("vendor_id").agg(
            event_count=("event_id", "count"),
            event_severity_sum=("severity_score", "sum"),
        )
        vendors["event_count"] = vendors["vendor_id"].map(ev_agg["event_count"]).fillna(0.0)
        vendors["event_severity_sum"] = (
            vendors["vendor_id"].map(ev_agg["event_severity_sum"]).fillna(0.0)
        )
    else:
        vendors["event_count"] = 0.0
        vendors["event_severity_sum"] = 0.0

    if not dataset.transactions.empty:
        distressed = dataset.transactions["status"].isin(["Disputed", "Overdue"]).astype(float)
        tx_rate = distressed.groupby(dataset.transactions["vendor_id"]).mean()
        vendors["tx_distress_rate"] = vendors["vendor_id"].map(tx_rate).fillna(0.0)
    else:
        vendors["tx_distress_rate"] = 0.0

    vendors["has_sla_breach"] = vendors["sla_last_breach"].notna().astype(float)
    vendors["is_compliant_num"] = vendors["is_compliant"].fillna(False).astype(float)

    v_numeric = [
        "exposure_amount",
        "expected_loss",
        "inherent_risk_score",
        "residual_risk_score",
        "sla_uptime",
        "sla_response_ms",
        "has_sla_breach",
        "is_compliant_num",
        "event_count",
        "event_severity_sum",
        "tx_distress_rate",
    ]
    v_numeric = [c for c in v_numeric if c in vendors.columns]
    v_categorical = [
        c for c in ["sector", "service_category", "criticality", "state"] if c in vendors.columns
    ]
    v_feats, v_feat_names = _encode_numeric_and_categorical(
        vendors,
        v_numeric,
        v_categorical,
        log1p_cols=("exposure_amount", "expected_loss"),
    )

    fp_categorical = [c for c in ["type", "criticality"] if c in fps.columns]
    fp_feats, fp_feat_names = _encode_numeric_and_categorical(fps, [], fp_categorical)

    vendor_ids = vendors["vendor_id"].astype(str).tolist()
    fp_ids = fps["fourth_party_id"].astype(str).tolist()
    vendor_to_idx = {vid: i for i, vid in enumerate(vendor_ids)}
    fp_to_idx = {fid: i for i, fid in enumerate(fp_ids)}

    deps = dataset.dependencies.drop_duplicates(subset=["vendor_id", "fourth_party_id"])
    edge_rows = [
        (vendor_to_idx[str(row.vendor_id)], fp_to_idx[str(row.fourth_party_id)])
        for row in deps.itertuples(index=False)
        if str(row.vendor_id) in vendor_to_idx and str(row.fourth_party_id) in fp_to_idx
    ]
    edges = (
        np.array(edge_rows, dtype=np.int64)
        if edge_rows
        else np.zeros((0, 2), dtype=np.int64)
    )

    return BipartiteGraphData(
        vendor_ids=vendor_ids,
        vendor_names=dict(zip(vendor_ids, vendors["legal_name"].astype(str), strict=True)),
        fourth_party_ids=fp_ids,
        fourth_party_names=dict(zip(fp_ids, fps["legal_name"].astype(str), strict=True)),
        vendor_to_idx=vendor_to_idx,
        fp_to_idx=fp_to_idx,
        vendor_features=v_feats,
        fp_features=fp_feats,
        vendor_feature_names=v_feat_names,
        fp_feature_names=fp_feat_names,
        edges=edges,
    )
