# CLAUDE.md

Guidance for Claude Code (and any contributor) working in this repository.

## Project Type
Advanced analytics / data science project. Code here supports data ingestion,
transformation, modeling, and presentation of results. Treat this as
production software, not a notebook dump.

## Core Design Principles

1. **No God modules, classes, or methods.**
   - Every module has one responsibility (ingestion, transformation, modeling,
     serving, visualization - never mixed).
   - A class should be describable in one sentence without "and".
   - A function/method should do one thing; if it needs a comment to separate
     "sections", split it.
   - Hard limits as a smell-check (not a hard rule to game): ~300 lines per
     module, ~200 lines per class, ~40 lines per function. Exceeding these is
     a signal to refactor, not a target to hit.

2. **Separation of concerns.**
   - `data/` - raw and intermediate data (never committed if large/sensitive).
   - `src/ingestion/` - loading and validating raw data.
   - `src/transforms/` - pure functions for cleaning/feature engineering.
   - `src/models/` - training, inference, evaluation logic.
   - `src/api/` - FastAPI service layer (thin - delegates to `src/`, no logic).
   - `src/viz/` - Dash/Plotly app layer (thin - delegates to `src/`, no logic).
   - `tests/` - mirrors `src/` structure 1:1.
   - Business/analytical logic never lives inside API routes or Dash
     callbacks. Routes and callbacks orchestrate; they don't compute.

3. **Composition over inheritance.** Prefer small, composable functions and
   dependency injection over deep class hierarchies.

4. **Pure functions where possible.** Transformation and feature-engineering
   code should be side-effect-free and unit-testable without I/O.

5. **Explicit over implicit.** No hidden global state, no magic singletons,
   no mutation of shared objects across modules. Configuration is passed
   explicitly (e.g. via pydantic settings objects), not read ad hoc from
   env vars scattered through the codebase.

## Tech Stack Conventions

### APIs
- **FastAPI** for all HTTP services.
- Use pydantic models for request/response schemas - never raw dicts.
- Routers per resource/domain (`routers/predictions.py`, `routers/health.py`),
  registered in a slim `main.py`.
- Dependency injection (`Depends`) for shared resources (DB sessions, model
  handles, config) - no module-level globals holding state.
- Async endpoints for I/O-bound work; keep CPU-bound work off the event loop
  (background tasks / workers).

### Visualization
- **Dash + Plotly**, styled with **dash-bootstrap-components** using the
  **Minty** theme:
  ```python
  import dash_bootstrap_components as dbc
  app = Dash(__name__, external_stylesheets=[dbc.themes.MINTY])
  ```
- Layouts built from small, reusable component functions (one function per
  card/section), not one giant `layout = html.Div([...huge tree...])`.
- Callbacks stay thin: parse inputs, call a function from `src/`, format
  output. No analysis logic inside `@app.callback`.
- Use `dcc.Store` for client-side state instead of global Python variables
  (Dash apps are multi-user; module-level mutable state will leak/break).

### Data & Modeling
- Validate inputs at every boundary (pydantic, pandera, or explicit schema
  checks) - fail fast with clear errors rather than propagating bad data.
- Keep feature engineering, training, and evaluation as separate, testable
  steps - not one `run_everything()` method.
- Persist model artifacts with clear versioning (e.g. filename or registry
  entry includes date/hash/params), never silently overwrite.
- Random seeds fixed and configurable for reproducibility.

## Code Quality Bar
- Type hints everywhere; run mypy/pyright if configured.
- Docstrings on public functions/classes (purpose, params, returns).
- Formatting via `black`/`ruff format`; linting via `ruff`.
- Every new module ships with corresponding tests in `tests/`.
- No commented-out code, no debug `print`s left in - use `logging`.
- Prefer small PRs / commits scoped to one concern.

## When Adding a Feature
1. Identify which layer it belongs to (ingestion / transform / model / api /
   viz). If it touches more than one, split the work accordingly.
2. Write or update the pure logic in `src/` first, with tests.
3. Wire it into FastAPI route or Dash callback as a thin adapter.
4. Update this file if a new convention or module category is introduced.

## Anti-Patterns to Reject on Sight
- A `utils.py` that becomes a dumping ground for unrelated helpers.
- A class named `Manager`, `Handler`, or `Processor` that does five
  unrelated things.
- Dash callbacks or FastAPI routes containing data transformation logic.
- Global mutable state shared across requests/sessions.
- Notebook-style scripts promoted to "production" without refactoring into
  the module structure above.
