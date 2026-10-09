# Transaction-Network Graph Analytics (graphapp)

> Governed by `business_projects/CLAUDE.md` (portfolio standards). This file holds only what is
> specific to this repo. Deviations from base are listed at the end.

## Overview

The app does graph analytics on transaction networks for fraud and AML detection (`pyproject.toml`).
The pipeline (`src/pipeline.py`) turns raw transactions into node and edge tables in SQLite. On top
of that it runs:

- entity resolution;
- graph construction;
- centrality, community and temporal analysis;
- corridor analysis;
- risk scoring.

Results are served by a FastAPI service and a Dash dashboard. Synthetic transaction and typology
feeds come from `src/transforms/synthetic.py`.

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
  - `src/graphs/`: construction, centrality (approximate betweenness for large graphs), community,
    temporal, entity resolution;
  - `src/transforms/`: edges, nodes, corridors, binning, stats.
- **Risk scoring:** `src/models/risk_scoring.py`.
- **Technical write-up:** `docs/graphapp_documentation.pdf`.

## Repository structure (verified 2026-10-09)

```text
src/
|-- config.py, logging_config.py, pipeline.py   # pipeline sequences stages, no analysis logic
|-- ingestion/      # data_quality.py, sqlite_store.py
|-- transforms/     # pure functions: edges, nodes, corridors, binning, stats, temporal, top_tables,
|                   # entity_resolution, synthetic (generators)
|-- graphs/         # construction, loading, centrality, community, temporal, entity_resolution, styling
|-- models/         # risk_scoring.py
|-- api/            # main.py, dependencies.py, routers/ (health, pipeline, graphs, entities, corridors,
|                   # temporal, risk, data_quality), schemas/
|-- viz/            # Dash (MINTY): app.py, layout.py, sections.py, figures.py, callbacks/, components/
|-- common/         # formatting.py, timing.py
|-- data/           # network.db, results/
`-- tests/          # mirrors src/ (moved here from root tests/ -- uncommitted, see below)
docs/               # graphapp_documentation.pdf/.tex
```

## Current state (verified 2026-10-09; re-verify, delete what is stale)

- **Tests:** `PYTHONPATH=. python3 -m pytest -q src/tests` gives **188 passed**. Root
  `pytest -q` finds no tests.
- **Type check:** `mypy src` gives **Success: no issues found in 120 source files**.
- **Uncommitted move:** the working tree deletes 48 files under root `tests/` (2,199 lines) and adds
  an untracked `src/tests/`, which looks like a move in progress. It is not committed. Decide where
  tests live and commit the move.
- **Data:** synthetic feeds. Whether any real data has been loaded was not checked.

## Known issues and open modelling questions

- Tests under `src/` conflict with base §13 ("`tests/` mirrors `src/`"). Either move them back to
  root `tests/` or record a deviation.
- `graphapp_modules.txt` (untracked) is a stale dump.

## Deviations from base

- The layering is ingestion / transforms / graphs / models / api / viz rather than domain / session
  / repository / ui. `pipeline.py` plays the Session role, `ingestion/sqlite_store.py` the
  repository role, and `viz/` the UI role. Logic never lives in API routers or Dash callbacks.
- The synthetic generators live in `src/transforms/synthetic.py`, not an isolated `syntheticdata/`.
  Analytics must not import them.
- `requires-python = ">=3.10"` (`pyproject.toml`).
