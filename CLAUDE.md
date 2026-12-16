# Graph Analytics Workbench — AML & TPRM (graphapp)

> Governed by `business_projects/CLAUDE.md` (portfolio standards). This file holds only what is
> specific to this repo. Deviations from base are listed at the end.

## Overview

The app does graph analytics across two risk domains on a shared NetworkX/pandas core:

1. **AML Transaction Networks (`src/pipeline.py`, `src/data/network.db`):** turns raw transactions
   into versioned node and edge tables in SQLite, then runs entity resolution, graph construction,
   centrality, Louvain community detection, temporal pass-through analysis, corridor analysis,
   six-signal explainable risk scoring, and data-quality checks.
2. **Third-Party Risk Management (`src/tprm_pipeline.py`, `src/data/tprm.db`):** ingests operational
   TPRM CSV tables (`src/data/tprm_data/`), builds the bipartite Vendor ↔ Fourth-Party dependency
   graph, and runs fourth-party centrality, failure blast-radius/cascade impact, Louvain
   concentration clusters, six-signal explainable vendor risk scoring, exposure corridors, temporal
   incident/payment/lifecycle trends, exact & fuzzy vendor entity resolution, and TPRM data quality.
3. **Formal KRI Registry & RAG Governance (`src/models/kri.py`, `aml_kri.py`, `tprm_kri.py`):**
   evaluates 10 Leading & Diagnostic KRIs per domain with validated Green/Amber/Red thresholds,
   governance owners, top drivers, and append-only SQLite snapshot history (`kri_history` /
   `tprm_kri_history`).

Results are served by a FastAPI service (`/health`, `/pipeline`, `/graph`, `/temporal`, `/risk`,
`/entities`, `/corridors`, `/data-quality`, `/kri`, `/tprm/*`), a dual-tab Dash dashboard with
top-of-tab Executive KRI RAG Scorecards, and a unified CLI (`graphapp` / `python3 -m src.cli`).
An optional GNN experimentation scaffold (`src/gnn/`) prepares leakage-safe bipartite link
prediction (heuristic baseline, pure-PyTorch Bipartite GraphSAGE, and PyTorch Geometric adapter)
for scaling to large real-world datasets. Synthetic AML transaction feeds come from the shared
`amldata` package (`amldata.aml.flat_transactions`; `pip install -e ../packages/amldata`).

## Primary objectives

These were drafted on 2026-10-09 from `pyproject.toml`, the module layout and
`docs/graphapp_documentation.pdf` (not read). The owner should confirm the wording.

1. **Trustworthy network data.** Ingest and quality-check transactions, resolve entities, and
   persist versioned node and edge tables.
2. **Network structure.** Build transaction graphs and measure centrality, communities, temporal
   dynamics and payment corridors to expose suspicious structures.
3. **Risk scoring.** Score entities from network features for fraud and AML triage.
4. **Explorable results.** Serve every result through thin API routers and a Dash dashboard.

## Domain mathematics and sources

- **Graph methods:**
  - `src/graphs/`: construction, centrality (approximate betweenness for large graphs), community
    (Louvain), temporal, entity resolution, styling, and `tprm.py` (bipartite dependency graph,
    fourth-party centrality, concentration clusters);
  - `src/transforms/`: edges, nodes, corridors, binning, stats, temporal, entity resolution, and
    `tprm.py` (blast-radius/cascade impact, exposure corridors, temporal summaries, duplicate vendors).
- **Risk scoring & KRI governance:**
  - `src/models/risk_scoring.py` (AML 6-signal composite score) & `src/models/tprm_risk.py` (TPRM
    6-signal composite vendor score);
  - `src/models/kri.py`, `src/models/aml_kri.py`, `src/models/tprm_kri.py` (formal KRI registry,
    RAG thresholds, snapshot persistence).
- **Technical write-up:** `docs/graphapp_documentation.pdf` (source: `docs/graphapp_documentation.tex`).

## Repository structure (verified 2026-12-16)

```text
src/
|-- config.py, logging_config.py, pipeline.py, tprm_pipeline.py, cli.py
|-- ingestion/      # data_quality.py, sqlite_store.py, tprm_store.py, tprm_quality.py
|-- transforms/     # pure functions: edges, nodes, corridors, binning, stats, temporal, top_tables,
|                   # entity_resolution, tprm
|-- graphs/         # construction, loading, centrality, community, temporal, entity_resolution,
|                   # styling, tprm
|-- models/         # risk_scoring.py, tprm_risk.py, kri.py, aml_kri.py, tprm_kri.py
|-- gnn/            # link-prediction scaffold: features.py, splitting.py, evaluation.py,
|                   # models.py (Baseline, BipartiteGraphSAGE, PyGHeteroSAGEAdapter), experiment.py
|-- api/            # main.py, dependencies.py, routers/ (health, pipeline, graphs, entities,
|                   # corridors, temporal, risk, data_quality, kri, tprm), schemas/
|-- viz/            # Dash (MINTY) dual-tab UI: app.py, layout.py, sections.py, kri_section.py,
|                   # figures.py, callbacks/, components/, tprm/
|-- common/         # formatting.py, timing.py
|-- data/           # network.db, tprm.db, tprm_data/, results/
`-- tests/          # mirrors src/ (205 tests)
docs/               # graphapp_documentation.pdf/.tex
```

## Current state (verified 2026-12-16)

- **Tests:** `PYTHONPATH=. python3 -m pytest -q src/tests` gives **205 passed**.
- **Type check:** `mypy src` gives **Success: no issues found in 153 source files**.
- **Lint:** `ruff check src` gives **All checks passed!**.
- **Uncommitted move:** the working tree deletes 48 files under root `tests/` (2,199 lines) and adds
  an untracked `src/tests/`, which looks like a move in progress. Decide where tests live and commit
  the move.
- **Data:** AML data in `src/data/network.db` (`amldata`: 16,940 rows) and synthetic TPRM data in
  `src/data/tprm_data/` ingested into `src/data/tprm.db` (250 vendors, 25 fourth parties, 1,013
  dependencies).

## Known issues and open modelling questions

- Tests under `src/` conflict with base §13 ("`tests/` mirrors `src/`"). Either move them back to
  root `tests/` or record a deviation.
- `graphapp_modules.txt` (untracked) is a stale dump.

## Deviations from base

- The layering is ingestion / transforms / graphs / models / api / viz rather than domain / session
  / repository / ui. `pipeline.py` plays the Session role, `ingestion/sqlite_store.py` the
  repository role, and `viz/` the UI role. Logic never lives in API routers or Dash callbacks.
- Synthetic generators are not in this repo: they live in `amldata` (`packages/amldata`), moved from `src/transforms/synthetic.py` on 2026-10-17.
  Analytics must not import them.
- `requires-python = ">=3.10"` (`pyproject.toml`).
