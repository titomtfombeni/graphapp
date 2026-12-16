"""Pluggable LinkPredictor protocol, non-GNN baseline, pure-PyTorch Bipartite GraphSAGE,
and PyTorch Geometric adapter scaffold.

Any new graph model (e.g. R-GCN, HGT, Temporal GNN) only needs to satisfy the
``LinkPredictor`` protocol to plug directly into the experiment runner and
benchmark comparison table.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np

from src.gnn.evaluation import compute_roc_auc
from src.gnn.features import BipartiteGraphData
from src.gnn.splitting import BipartiteEdgeSplit, sample_bipartite_negatives


class LinkPredictor(Protocol):
    """Contract every link-prediction baseline or GNN must satisfy."""

    name: str

    def fit(self, data: BipartiteGraphData, split: BipartiteEdgeSplit) -> None: ...

    def score_pairs(self, data: BipartiteGraphData, pairs: np.ndarray) -> np.ndarray: ...

    def embed_nodes(self, data: BipartiteGraphData) -> Dict[str, np.ndarray]: ...


class HeuristicBaselinePredictor:
    """Stage-1 non-GNN benchmark: vendor feature similarity to fourth-party profiles + degree prior.

    Uses ONLY ``split.train_pos`` edges to build each fourth party's mean dependent-vendor
    feature profile and popularity prior. Any GNN must beat this baseline on held-out edges
    to justify deep-learning complexity.
    """

    name = "heuristic_profile_baseline"

    def __init__(self, popularity_weight: float = 0.5) -> None:
        self.popularity_weight = popularity_weight
        self._fp_profiles: Optional[np.ndarray] = None
        self._fp_popularity: Optional[np.ndarray] = None

    def fit(self, data: BipartiteGraphData, split: BipartiteEdgeSplit) -> None:
        n_fp = data.num_fourth_parties
        feat_dim = data.vendor_features.shape[1]
        profiles = np.zeros((n_fp, feat_dim), dtype=np.float32)
        counts = np.zeros(n_fp, dtype=np.float32)

        for v_idx, fp_idx in split.train_pos:
            profiles[fp_idx] += data.vendor_features[v_idx]
            counts[fp_idx] += 1.0

        nonzero = counts > 0
        profiles[nonzero] /= counts[nonzero, None]

        # Normalise profiles to unit L2 norm for cosine similarity
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        profiles = np.divide(profiles, np.where(norms < 1e-8, 1.0, norms))

        pop = counts / max(float(counts.max()), 1.0)
        self._fp_profiles = profiles
        self._fp_popularity = pop

    def score_pairs(self, data: BipartiteGraphData, pairs: np.ndarray) -> np.ndarray:
        assert self._fp_profiles is not None and self._fp_popularity is not None
        if len(pairs) == 0:
            return np.zeros(0, dtype=np.float64)

        v_feats = data.vendor_features[pairs[:, 0]]
        v_norms = np.linalg.norm(v_feats, axis=1, keepdims=True)
        v_unit = np.divide(v_feats, np.where(v_norms < 1e-8, 1.0, v_norms))

        fp_unit = self._fp_profiles[pairs[:, 1]]
        cosine = np.sum(v_unit * fp_unit, axis=1)
        # Map cosine [-1, 1] -> [0, 1] and blend with training popularity prior
        sim_score = 0.5 * (cosine + 1.0)
        pop_score = self._fp_popularity[pairs[:, 1]]
        w = self.popularity_weight
        return ((1.0 - w) * sim_score + w * pop_score).astype(np.float64)

    def embed_nodes(self, data: BipartiteGraphData) -> Dict[str, np.ndarray]:
        assert self._fp_profiles is not None
        return {
            "vendor": data.vendor_features.copy(),
            "fourth_party": self._fp_profiles.copy(),
        }


@dataclass
class GraphSAGEConfig:
    """Hyperparameters for the pure-PyTorch Bipartite GraphSAGE encoder."""

    hidden_dim: int = 32
    embed_dim: int = 16
    epochs: int = 120
    lr: float = 0.01
    weight_decay: float = 1e-4
    dropout: float = 0.1
    seed: int = 42


class BipartiteGraphSAGEPredictor:
    """Inductive 2-layer Bipartite GraphSAGE link predictor in pure PyTorch.

    Performs mean-aggregation message passing strictly over ``split.train_pos``:
    - Layer 1 projects vendor & fourth-party raw features and exchanges messages
      across bipartite edges (with self-feature concatenation, as in Hamilton et al. 2017).
    - Layer 2 exchanges 2-hop neighbourhood context (vendor -> 4th party -> peer vendors).
    - Unmapped / blind-spot vendors (degree 0) still receive valid inductive embeddings
      from their self-feature projection branch, allowing candidate missing-dependency scoring.

    Requires ``torch`` (already optional via ``pip install -e '.[gnn]'``), with no
    dependency on ``torch_geometric``.
    """

    name = "bipartite_graphsage"

    def __init__(self, config: Optional[GraphSAGEConfig] = None) -> None:
        self.config = config or GraphSAGEConfig()
        self._vendor_emb: Optional[np.ndarray] = None
        self._fp_emb: Optional[np.ndarray] = None
        self._decoder_bias: float = 0.0
        self.train_history: list[Dict[str, float]] = []

    def fit(self, data: BipartiteGraphData, split: BipartiteEdgeSplit) -> None:
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for BipartiteGraphSAGEPredictor. "
                "Install optional GNN extras via: pip install -e '.[gnn]'."
            ) from exc

        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        x_v = torch.tensor(data.vendor_features, dtype=torch.float32, device=device)
        x_f = torch.tensor(data.fp_features, dtype=torch.float32, device=device)
        train_pos = split.train_pos
        n_v, n_f = data.num_vendors, data.num_fourth_parties

        # Build sparse mean-aggregation matrices strictly from train_pos edges
        v_to_f_mat, f_to_v_mat = self._build_mean_adj_tensors(train_pos, n_v, n_f, device)

        class _BipartiteSAGE(nn.Module):
            def __init__(self, in_v: int, in_f: int, hidden: int, out: int, dropout: float):
                super().__init__()
                self.v_in = nn.Linear(in_v, hidden)
                self.f_in = nn.Linear(in_f, hidden)
                self.v_sage1 = nn.Linear(hidden * 2, hidden)
                self.f_sage1 = nn.Linear(hidden * 2, hidden)
                self.v_sage2 = nn.Linear(hidden * 2, out)
                self.f_sage2 = nn.Linear(hidden * 2, out)
                self.bias = nn.Parameter(torch.zeros(1))
                self.dropout = dropout

            def encode(
                self,
                xv: torch.Tensor,
                xf: torch.Tensor,
                adj_v_from_f: torch.Tensor,
                adj_f_from_v: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                hv0 = F.relu(self.v_in(xv))
                hf0 = F.relu(self.f_in(xf))

                # Layer 1 bipartite message passing
                msg_v1 = torch.sparse.mm(adj_v_from_f, hf0)
                msg_f1 = torch.sparse.mm(adj_f_from_v, hv0)
                hv1 = F.dropout(
                    F.relu(self.v_sage1(torch.cat([hv0, msg_v1], dim=-1))),
                    p=self.dropout,
                    training=self.training,
                )
                hf1 = F.dropout(
                    F.relu(self.f_sage1(torch.cat([hf0, msg_f1], dim=-1))),
                    p=self.dropout,
                    training=self.training,
                )

                # Layer 2 bipartite message passing (captures 2-hop peer context)
                msg_v2 = torch.sparse.mm(adj_v_from_f, hf1)
                msg_f2 = torch.sparse.mm(adj_f_from_v, hv1)
                zv = self.v_sage2(torch.cat([hv1, msg_v2], dim=-1))
                zf = self.f_sage2(torch.cat([hf1, msg_f2], dim=-1))
                return zv, zf

            def decode_logits(
                self, zv: torch.Tensor, zf: torch.Tensor, pairs: torch.Tensor
            ) -> torch.Tensor:
                return (zv[pairs[:, 0]] * zf[pairs[:, 1]]).sum(dim=-1) + self.bias

        model = _BipartiteSAGE(
            in_v=data.vendor_features.shape[1],
            in_f=data.fp_features.shape[1],
            hidden=cfg.hidden_dim,
            out=cfg.embed_dim,
            dropout=cfg.dropout,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        train_pos_set = {(int(u), int(v)) for u, v in train_pos}
        pos_tensor = torch.tensor(train_pos, dtype=torch.long, device=device)
        val_pos_t = torch.tensor(split.val_pos, dtype=torch.long, device=device)
        val_neg_t = torch.tensor(split.val_neg, dtype=torch.long, device=device)

        best_val_auc = -1.0
        best_state: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        self.train_history = []

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            optimizer.zero_grad()

            neg_pairs = sample_bipartite_negatives(
                n_v, n_f, train_pos_set, len(train_pos), rng
            )
            neg_tensor = torch.tensor(neg_pairs, dtype=torch.long, device=device)

            zv, zf = model.encode(x_v, x_f, f_to_v_mat, v_to_f_mat)
            pos_logits = model.decode_logits(zv, zf, pos_tensor)
            neg_logits = model.decode_logits(zv, zf, neg_tensor)

            logits = torch.cat([pos_logits, neg_logits], dim=0)
            labels = torch.cat(
                [torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0
            )
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()

            if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
                model.eval()
                with torch.no_grad():
                    zv_e, zf_e = model.encode(x_v, x_f, f_to_v_mat, v_to_f_mat)
                    if len(split.val_pos) > 0 and len(split.val_neg) > 0:
                        vp = torch.sigmoid(model.decode_logits(zv_e, zf_e, val_pos_t)).cpu().numpy()
                        vn = torch.sigmoid(model.decode_logits(zv_e, zf_e, val_neg_t)).cpu().numpy()
                        val_auc = compute_roc_auc(vp, vn)
                    else:
                        val_auc = 0.5
                    self.train_history.append(
                        {"epoch": float(epoch), "loss": float(loss.item()), "val_auc": val_auc}
                    )
                    if val_auc >= best_val_auc:
                        best_val_auc = val_auc
                        best_state = (
                            zv_e.cpu().numpy(),
                            zf_e.cpu().numpy(),
                            float(model.bias.item()),
                        )

        assert best_state is not None
        self._vendor_emb, self._fp_emb, self._decoder_bias = best_state

    @staticmethod
    def _build_mean_adj_tensors(
        edges: np.ndarray, n_v: int, n_f: int, device: Any
    ) -> Tuple[Any, Any]:
        """Build row-normalised sparse bipartite aggregation matrices ``(v->f, f->v)``."""
        import torch

        if len(edges) == 0:
            empty_vf = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros(0, dtype=torch.float32),
                size=(n_f, n_v),
                device=device,
            ).coalesce()
            empty_fv = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros(0, dtype=torch.float32),
                size=(n_v, n_f),
                device=device,
            ).coalesce()
            return empty_vf, empty_fv

        v_idx = edges[:, 0]
        f_idx = edges[:, 1]

        # Matrix A_vf of shape (n_f, n_v): aggregates vendor features into each fourth party
        deg_f = np.bincount(f_idx, minlength=n_f).astype(np.float32)
        w_vf = 1.0 / np.maximum(deg_f[f_idx], 1.0)
        idx_vf = torch.tensor(np.vstack([f_idx, v_idx]), dtype=torch.long, device=device)
        adj_vf = torch.sparse_coo_tensor(
            idx_vf,
            torch.tensor(w_vf, dtype=torch.float32, device=device),
            size=(n_f, n_v),
            device=device,
        ).coalesce()

        # Matrix A_fv of shape (n_v, n_f): aggregates fourth-party features into each vendor
        deg_v = np.bincount(v_idx, minlength=n_v).astype(np.float32)
        w_fv = 1.0 / np.maximum(deg_v[v_idx], 1.0)
        idx_fv = torch.tensor(np.vstack([v_idx, f_idx]), dtype=torch.long, device=device)
        adj_fv = torch.sparse_coo_tensor(
            idx_fv,
            torch.tensor(w_fv, dtype=torch.float32, device=device),
            size=(n_v, n_f),
            device=device,
        ).coalesce()

        return adj_vf, adj_fv

    def score_pairs(self, data: BipartiteGraphData, pairs: np.ndarray) -> np.ndarray:
        assert self._vendor_emb is not None and self._fp_emb is not None
        if len(pairs) == 0:
            return np.zeros(0, dtype=np.float64)
        logits = (
            np.sum(self._vendor_emb[pairs[:, 0]] * self._fp_emb[pairs[:, 1]], axis=1)
            + self._decoder_bias
        )
        # Stable sigmoid
        logits = np.clip(logits, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)

    def embed_nodes(self, data: BipartiteGraphData) -> Dict[str, np.ndarray]:
        assert self._vendor_emb is not None and self._fp_emb is not None
        return {
            "vendor": self._vendor_emb.copy(),
            "fourth_party": self._fp_emb.copy(),
        }


class PyGHeteroSAGEAdapter:
    """Production-scale adapter scaffold for PyTorch Geometric (100k-10M+ node graphs).

    When scaling beyond in-memory full-batch message passing, install PyTorch Geometric
    (``pip install -e '.[gnn]'``) and replace full-batch encoding with mini-batch
    neighbour sampling via ``torch_geometric.loader.LinkNeighborLoader`` over
    ``data.to_pyg_heterodata(split.train_pos)``.
    """

    name = "pyg_hetero_graphsage"

    def __init__(self, hidden_dim: int = 64, num_neighbors: Tuple[int, int] = (15, 10)) -> None:
        self.hidden_dim = hidden_dim
        self.num_neighbors = num_neighbors

    def fit(self, data: BipartiteGraphData, split: BipartiteEdgeSplit) -> None:
        # Triggers clear install guidance if torch_geometric is not installed
        _ = data.to_pyg_heterodata(split.train_pos)
        raise NotImplementedError(
            "PyGHeteroSAGEAdapter is a production-scale scaffold. Wire "
            "torch_geometric.nn.HeteroConv with SAGEConv and "
            "LinkNeighborLoader(num_neighbors=self.num_neighbors) when scaling to >50k nodes."
        )

    def score_pairs(self, data: BipartiteGraphData, pairs: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Fit PyGHeteroSAGEAdapter with torch_geometric first.")

    def embed_nodes(self, data: BipartiteGraphData) -> Dict[str, np.ndarray]:
        raise NotImplementedError("Fit PyGHeteroSAGEAdapter with torch_geometric first.")
