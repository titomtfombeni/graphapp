"""Tests for the GNN link-prediction experimentation scaffold."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from src.config import DATA_DIR
from src.gnn.evaluation import (
    compute_average_precision,
    compute_hits_at_k,
    compute_mrr,
    compute_roc_auc,
    evaluate_link_predictions,
)
from src.gnn.experiment import run_tprm_link_prediction_experiment
from src.gnn.features import BipartiteGraphData, build_tprm_bipartite_data
from src.gnn.models import (
    BipartiteGraphSAGEPredictor,
    GraphSAGEConfig,
    HeuristicBaselinePredictor,
    LinkPredictor,
    PyGHeteroSAGEAdapter,
)
from src.gnn.splitting import BipartiteEdgeSplit, split_bipartite_edges
from src.ingestion.tprm_store import load_tprm_csvs


def test_split_bipartite_edges_is_disjoint_and_leakage_free():
    edges = np.array([[v, f] for v in range(10) for f in range(3)], dtype=np.int64)
    split = split_bipartite_edges(
        edges, num_vendors=10, num_fourth_parties=5, val_ratio=0.2, test_ratio=0.2, seed=7
    )

    train_set = {(int(u), int(v)) for u, v in split.train_pos}
    val_set = {(int(u), int(v)) for u, v in split.val_pos}
    test_set = {(int(u), int(v)) for u, v in split.test_pos}
    all_pos = train_set | val_set | test_set
    val_neg_set = {(int(u), int(v)) for u, v in split.val_neg}
    test_neg_set = {(int(u), int(v)) for u, v in split.test_neg}

    assert len(train_set) + len(val_set) + len(test_set) == len(edges)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert val_neg_set.isdisjoint(all_pos)
    assert test_neg_set.isdisjoint(all_pos)
    assert val_neg_set.isdisjoint(test_neg_set)

    with pytest.raises(ValueError):
        split_bipartite_edges(edges, 10, 5, val_ratio=0.6, test_ratio=0.5)


def test_evaluation_metrics_exactness():
    # Perfect separation
    pos = np.array([0.9, 0.85, 0.8])
    neg = np.array([0.2, 0.15, 0.1, 0.05])
    assert compute_roc_auc(pos, neg) == pytest.approx(1.0)
    assert compute_average_precision(pos, neg) == pytest.approx(1.0)
    assert compute_hits_at_k(pos, neg, k=1) == pytest.approx(1.0)
    assert compute_mrr(pos, neg) == pytest.approx(1.0)

    # Complete inversion
    assert compute_roc_auc(neg, pos) == pytest.approx(0.0)
    metrics = evaluate_link_predictions("demo", "test", pos, neg)
    assert metrics.roc_auc == pytest.approx(1.0)


def test_tprm_link_prediction_experiment_end_to_end(tmp_path: Path):
    ds = load_tprm_csvs(DATA_DIR / "tprm_data")
    data = build_tprm_bipartite_data(ds)

    assert data.num_vendors == 250
    assert data.num_fourth_parties == 25
    assert data.num_edges == 1013
    assert len(data.unmapped_vendor_indices()) == 6
    assert data.vendor_features.shape[0] == 250
    assert data.fp_features.shape[0] == 25

    # Run fast benchmark with baseline + lightweight pure-PyTorch GraphSAGE
    predictors: List[LinkPredictor] = [
        HeuristicBaselinePredictor(),
        BipartiteGraphSAGEPredictor(GraphSAGEConfig(hidden_dim=16, embed_dim=8, epochs=25)),
    ]
    result = run_tprm_link_prediction_experiment(
        ds,
        predictors=predictors,
        output_dir=tmp_path,
        top_k_blind_spots=3,
    )

    assert len(result.metrics) == 4  # 2 models x (val, test)
    assert set(result.comparison_table["model"]) == {
        "heuristic_profile_baseline",
        "bipartite_graphsage",
    }
    assert len(result.blind_spot_predictions) == 6 * 3 * 2  # 6 unmapped x top 3 x 2 models
    assert (tmp_path / "gnn_link_prediction_metrics.csv").exists()
    assert (tmp_path / "gnn_blind_spot_candidates.csv").exists()
    assert (tmp_path / "gnn_experiment_summary.json").exists()

    # Embeddings produced for both node types
    for pred in predictors:
        embs = pred.embed_nodes(data)
        assert embs["vendor"].shape[0] == 250
        assert embs["fourth_party"].shape[0] == 25


def test_custom_external_link_predictor_protocol_conformance():
    """Extensibility check: an external predictor satisfies LinkPredictor without inheritance."""

    class ConstantPredictor:
        name = "constant_dummy"

        def fit(self, data: BipartiteGraphData, split: BipartiteEdgeSplit) -> None:
            pass

        def score_pairs(self, data: BipartiteGraphData, pairs: np.ndarray) -> np.ndarray:
            return np.full(len(pairs), 0.5, dtype=np.float64)

        def embed_nodes(self, data: BipartiteGraphData) -> Dict[str, np.ndarray]:
            return {
                "vendor": np.zeros((data.num_vendors, 2), dtype=np.float32),
                "fourth_party": np.zeros((data.num_fourth_parties, 2), dtype=np.float32),
            }

    ds = load_tprm_csvs(DATA_DIR / "tprm_data")
    result = run_tprm_link_prediction_experiment(ds, predictors=[ConstantPredictor()])
    assert list(result.comparison_table["model"].unique()) == ["constant_dummy"]
    assert result.comparison_table["roc_auc"].iloc[0] == pytest.approx(0.5)


def test_pyg_adapter_fails_informatively_when_pyg_absent():
    ds = load_tprm_csvs(DATA_DIR / "tprm_data")
    data = build_tprm_bipartite_data(ds)
    split = split_bipartite_edges(data.edges, data.num_vendors, data.num_fourth_parties)
    adapter = PyGHeteroSAGEAdapter()
    try:
        import torch_geometric  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="PyTorch Geometric"):
            adapter.fit(data, split)
    else:
        with pytest.raises(NotImplementedError):
            adapter.fit(data, split)
