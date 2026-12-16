# GNN Experimentation Scaffolding (`src/gnn/`)

This package provides a **leakage-safe, benchmark-driven GNN scaffolding** designed to grow smoothly from small synthetic experiments (`~275` nodes in `src/data/tprm_data/`) to large real-life enterprise graphs (`100k–10M+` nodes/edges).

## Why this scaffold exists

Deep graph neural networks should never replace transparent baselines unless they **measurably beat a simpler non-GNN benchmark on identical held-out splits**. This scaffold enforces that discipline from day one:

1. **Feature extraction without target leakage** (`features.py`): converts raw operational tables into standardized numpy feature tensors + integer edge indices, with a `to_pyg_heterodata(train_edges)` bridge ready for PyTorch Geometric.
2. **Leakage-safe edge splitting** (`splitting.py`): guarantees message-passing adjacency matrices ONLY see `train_pos` edges; `val_pos` and `test_pos` links are strictly withheld, and negative pairs are sampled strictly from non-edges.
3. **Standardised metrics** (`evaluation.py`): pure-NumPy `ROC-AUC`, `Average Precision`, `Hits@10`, `Hits@25`, and `MRR`.
4. **Pluggable `LinkPredictor` protocol** (`models.py`):
   - `HeuristicBaselinePredictor` — Stage-1 non-GNN benchmark (vendor cosine similarity to fourth-party dependent-vendor profile + training popularity prior).
   - `BipartiteGraphSAGEPredictor` — Inductive 2-layer pure-PyTorch Bipartite GraphSAGE (no `torch_geometric` required). Scores unmapped/blind-spot vendors inductively via their self-feature projection branch.
   - `PyGHeteroSAGEAdapter` — Production-scale scaffold targeting `torch_geometric.nn.HeteroConv` + `LinkNeighborLoader` (mini-batch neighbour sampling) for large heterogeneous graphs.
5. **Reproducible experiment runner** (`experiment.py`): evaluates every predictor side-by-side and outputs candidate missing fourth-party dependencies for unmapped blind-spot vendors (strictly for human DDQ review).

## Running the experiment

```bash
# Optional GNN extras (torch is already used by BipartiteGraphSAGEPredictor;
# add torch-geometric when scaling to >50k nodes)
pip install -e ".[gnn]"

# Run the TPRM missing-dependency benchmark
python3 -m src.gnn.experiment
```

Artifacts are written to `src/data/results/gnn/`:
- `gnn_link_prediction_metrics.csv`
- `gnn_blind_spot_candidates.csv`
- `gnn_experiment_summary.json`

## Graduation checklist for large real-life datasets

Before promoting a GNN model into production triage (for TPRM or AML):

1. **Switch to chronological splits:** Replace random edge permutation in `split_bipartite_edges` with a strict timestamp cutoff (`edge_created_at < t_val < t_test`) so evaluation tests future link formation.
2. **Enable mini-batch neighbour sampling:** Wire `PyGHeteroSAGEAdapter` with `torch_geometric.loader.LinkNeighborLoader(num_neighbors=(15, 10))` over `data.to_pyg_heterodata(split.train_pos)` once the graph exceeds ~50k nodes or 500k edges.
3. **Beat the baseline on out-of-time splits:** Verify the GNN improves test `Average Precision` / `Hits@K` over `HeuristicBaselinePredictor` (and a tabular GBDT baseline where labels exist).
4. **Add explainability & plug in as one signal:** Pair predictions with `GNNExplainer` / `PGExplainer` subgraphs and wrap the model's score as a pluggable `RiskSignal` / `TPRMRiskSignal` rather than replacing the explainable KRI/risk layers.
