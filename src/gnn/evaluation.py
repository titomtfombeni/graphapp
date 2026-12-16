"""Standardised link-prediction evaluation metrics (pure NumPy, zero extra dependencies).

Every model — non-GNN baseline, pure-PyTorch GraphSAGE, or PyTorch Geometric
adapter — is scored through the exact same metrics on identical held-out edges.
"""

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd


@dataclass
class LinkEvalMetrics:
    """Held-out link-prediction metrics for one model and split."""

    model_name: str
    split_name: str
    num_pos: int
    num_neg: int
    roc_auc: float
    average_precision: float
    hits_at_10: float
    hits_at_25: float
    mrr: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "model": self.model_name,
            "split": self.split_name,
            "num_pos": self.num_pos,
            "num_neg": self.num_neg,
            "roc_auc": round(self.roc_auc, 4),
            "average_precision": round(self.average_precision, 4),
            "hits_at_10": round(self.hits_at_10, 4),
            "hits_at_25": round(self.hits_at_25, 4),
            "mrr": round(self.mrr, 4),
        }


def compute_roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with tie handling (0.5 per tie)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = float(np.sum(diff > 0))
    ties = float(np.sum(diff == 0))
    return (wins + 0.5 * ties) / (len(pos_scores) * len(neg_scores))


def compute_average_precision(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision)."""
    if len(pos_scores) == 0:
        return 0.0
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate(
        [np.ones(len(pos_scores), dtype=np.int32), np.zeros(len(neg_scores), dtype=np.int32)]
    )
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    ranks = np.arange(1, len(sorted_labels) + 1)
    precisions = tp / ranks
    return float(np.sum(precisions * sorted_labels) / len(pos_scores))


def compute_hits_at_k(pos_scores: np.ndarray, neg_scores: np.ndarray, k: int) -> float:
    """Fraction of positive edges ranked strictly above the k-th highest negative edge."""
    if len(pos_scores) == 0:
        return 0.0
    if len(neg_scores) < k:
        return 1.0
    kth_neg = float(np.sort(neg_scores)[-k])
    return float(np.mean(pos_scores > kth_neg))


def compute_mrr(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Mean Reciprocal Rank of each positive edge against all negative edges."""
    if len(pos_scores) == 0:
        return 0.0
    if len(neg_scores) == 0:
        return 1.0
    # Optimistic-average tie rank: 1 + count(neg > pos) + 0.5 * count(neg == pos)
    higher = np.sum(neg_scores[None, :] > pos_scores[:, None], axis=1)
    tied = np.sum(neg_scores[None, :] == pos_scores[:, None], axis=1)
    ranks = 1.0 + higher + 0.5 * tied
    return float(np.mean(1.0 / ranks))


def evaluate_link_predictions(
    model_name: str,
    split_name: str,
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
) -> LinkEvalMetrics:
    """Compute the full suite of link-prediction metrics."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    return LinkEvalMetrics(
        model_name=model_name,
        split_name=split_name,
        num_pos=len(pos),
        num_neg=len(neg),
        roc_auc=compute_roc_auc(pos, neg),
        average_precision=compute_average_precision(pos, neg),
        hits_at_10=compute_hits_at_k(pos, neg, k=10),
        hits_at_25=compute_hits_at_k(pos, neg, k=25),
        mrr=compute_mrr(pos, neg),
    )


def compare_models_table(metrics: Sequence[LinkEvalMetrics]) -> pd.DataFrame:
    """Format a sequence of ``LinkEvalMetrics`` into a comparison DataFrame."""
    return pd.DataFrame([m.to_dict() for m in metrics])
