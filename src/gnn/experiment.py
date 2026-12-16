"""Reproducible TPRM link-prediction experiment runner (baseline vs. GNN).

Run directly via::

    python3 -m src.gnn.experiment

Evaluates every registered ``LinkPredictor`` on identical leakage-safe held-out
edges, compares validation/test metrics side-by-side, and scores unmapped
blind-spot vendors to suggest candidate missing fourth-party dependencies for
human due-diligence review.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import TPRMConfig
from src.gnn.evaluation import LinkEvalMetrics, compare_models_table, evaluate_link_predictions
from src.gnn.features import BipartiteGraphData, build_tprm_bipartite_data
from src.gnn.models import (
    BipartiteGraphSAGEPredictor,
    GraphSAGEConfig,
    HeuristicBaselinePredictor,
    LinkPredictor,
)
from src.gnn.splitting import BipartiteEdgeSplit, split_bipartite_edges
from src.ingestion.tprm_store import TPRMDataset, load_tprm_csvs, read_tprm_dataset

logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """Structured output of a link-prediction benchmark run."""

    data: BipartiteGraphData
    split: BipartiteEdgeSplit
    metrics: List[LinkEvalMetrics]
    comparison_table: pd.DataFrame
    blind_spot_predictions: pd.DataFrame


def predict_blind_spot_dependencies(
    predictor: LinkPredictor,
    data: BipartiteGraphData,
    top_k: int = 3,
) -> pd.DataFrame:
    """Rank top-K candidate missing fourth-party dependencies for unmapped vendors.

    Explicitly a *review* output for TPRM analysts / DDQ follow-up — never
    auto-asserted into the dependency graph.
    """
    unmapped_v = data.unmapped_vendor_indices()
    columns = [
        "model",
        "vendor_id",
        "vendor_name",
        "fourth_party_id",
        "fourth_party_name",
        "predicted_score",
        "rank",
    ]
    if not unmapped_v or data.num_fourth_parties == 0:
        return pd.DataFrame(columns=columns)

    rows = []
    for v_idx in unmapped_v:
        pairs = np.column_stack(
            [
                np.full(data.num_fourth_parties, v_idx, dtype=np.int64),
                np.arange(data.num_fourth_parties, dtype=np.int64),
            ]
        )
        scores = predictor.score_pairs(data, pairs)
        top_fp_indices = np.argsort(-scores)[:top_k]
        vid = data.vendor_ids[v_idx]
        for rank, fp_idx in enumerate(top_fp_indices, start=1):
            fid = data.fourth_party_ids[int(fp_idx)]
            rows.append(
                {
                    "model": predictor.name,
                    "vendor_id": vid,
                    "vendor_name": data.vendor_names[vid],
                    "fourth_party_id": fid,
                    "fourth_party_name": data.fourth_party_names[fid],
                    "predicted_score": round(float(scores[int(fp_idx)]), 4),
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def default_predictors(
    sage_config: Optional[GraphSAGEConfig] = None,
    include_graphsage: bool = True,
) -> List[LinkPredictor]:
    """Build the default comparison set: Stage-1 non-GNN baseline + pure-PyTorch GraphSAGE."""
    predictors: List[LinkPredictor] = [HeuristicBaselinePredictor()]
    if include_graphsage:
        try:
            import torch  # noqa: F401

            predictors.append(BipartiteGraphSAGEPredictor(sage_config))
        except ImportError:
            logger.warning(
                "PyTorch not installed; running HeuristicBaselinePredictor only. "
                "Install optional extras via: pip install -e '.[gnn]'."
            )
    return predictors


def run_tprm_link_prediction_experiment(
    dataset: TPRMDataset,
    predictors: Optional[Sequence[LinkPredictor]] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    neg_ratio: int = 1,
    seed: int = 42,
    top_k_blind_spots: int = 3,
    output_dir: Optional[Path] = None,
) -> ExperimentResult:
    """Run an end-to-end, leakage-safe link-prediction benchmark on a TPRM dataset."""
    data = build_tprm_bipartite_data(dataset)
    split = split_bipartite_edges(
        data.edges,
        num_vendors=data.num_vendors,
        num_fourth_parties=data.num_fourth_parties,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        neg_ratio=neg_ratio,
        seed=seed,
    )
    active_predictors = list(predictors) if predictors is not None else default_predictors()

    all_metrics: List[LinkEvalMetrics] = []
    blind_spot_frames: List[pd.DataFrame] = []

    for predictor in active_predictors:
        predictor.fit(data, split)

        val_pos_scores = predictor.score_pairs(data, split.val_pos)
        val_neg_scores = predictor.score_pairs(data, split.val_neg)
        all_metrics.append(
            evaluate_link_predictions(predictor.name, "val", val_pos_scores, val_neg_scores)
        )

        test_pos_scores = predictor.score_pairs(data, split.test_pos)
        test_neg_scores = predictor.score_pairs(data, split.test_neg)
        all_metrics.append(
            evaluate_link_predictions(predictor.name, "test", test_pos_scores, test_neg_scores)
        )

        blind_spot_frames.append(
            predict_blind_spot_dependencies(predictor, data, top_k=top_k_blind_spots)
        )

    comparison = compare_models_table(all_metrics)
    blind_spots = (
        pd.concat(blind_spot_frames, ignore_index=True)
        if blind_spot_frames
        else pd.DataFrame()
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(output_dir / "gnn_link_prediction_metrics.csv", index=False)
        blind_spots.to_csv(output_dir / "gnn_blind_spot_candidates.csv", index=False)
        summary = {
            "num_vendors": data.num_vendors,
            "num_fourth_parties": data.num_fourth_parties,
            "num_edges_total": data.num_edges,
            "num_edges_train": len(split.train_pos),
            "num_edges_val": len(split.val_pos),
            "num_edges_test": len(split.test_pos),
            "unmapped_vendors": len(data.unmapped_vendor_indices()),
            "metrics": [m.to_dict() for m in all_metrics],
        }
        (output_dir / "gnn_experiment_summary.json").write_text(json.dumps(summary, indent=2))

    return ExperimentResult(
        data=data,
        split=split,
        metrics=all_metrics,
        comparison_table=comparison,
        blind_spot_predictions=blind_spots,
    )


def _load_default_tprm_dataset(config: TPRMConfig) -> TPRMDataset:
    if config.db_url.exists():
        try:
            return read_tprm_dataset(config)
        except Exception:
            pass
    return load_tprm_csvs(config.data_dir)


if __name__ == "__main__":
    cfg = TPRMConfig()
    ds = _load_default_tprm_dataset(cfg)
    result = run_tprm_link_prediction_experiment(
        ds,
        output_dir=cfg.db_dir / "results" / "gnn",
    )
    print("\n=== TPRM Missing-Dependency Link Prediction Benchmark ===")
    print(
        f"Graph: {result.data.num_vendors} vendors, {result.data.num_fourth_parties} 4th parties, "
        f"{result.data.num_edges} edges "
        f"(train={len(result.split.train_pos)}, val={len(result.split.val_pos)}, "
        f"test={len(result.split.test_pos)})"
    )
    print("\nHeld-Out Metrics (val / test):")
    print(result.comparison_table.to_string(index=False))
    if not result.blind_spot_predictions.empty:
        print(
            f"\nCandidate Missing Fourth-Party Dependencies for "
            f"{len(result.data.unmapped_vendor_indices())} Unmapped Blind-Spot Vendors "
            "(for human DDQ review):"
        )
        print(result.blind_spot_predictions.head(12).to_string(index=False))
