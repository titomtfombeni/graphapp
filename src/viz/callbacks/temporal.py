"""Thin callbacks for the temporal-activity card: timeline and pass-through view."""

from typing import Any, Dict, List, Optional, Tuple

from src.graphs.temporal import build_temporal_graphs, pass_through_history, snapshot_summary_table
from src.ingestion import sqlite_store
from src.transforms.temporal import split_into_windows
from src.viz.callbacks.shared import get_settings
from src.viz.figures import build_timeline_figure, empty_figure


def load_timeline(n_clicks: Optional[int], window: str) -> Tuple[List[dict], List[dict]]:
    """Build one graph per time window and flag pass-through accounts in each."""
    db_paths, model_params = get_settings()
    raw_data = sqlite_store.read_table(db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows)
    windows = split_into_windows(raw_data, model_params.date_field, window)

    graphs = build_temporal_graphs(windows, model_params)
    snapshot_rows = snapshot_summary_table(graphs).to_dict(orient="records")

    history = pass_through_history(windows, model_params)
    pass_through_rows = history[history["is_pass_through"]].to_dict(orient="records")

    return snapshot_rows, pass_through_rows


def render_timeline_figure(snapshot_rows: Optional[List[dict]]):
    if not snapshot_rows:
        return empty_figure('Click "Load timeline"')
    return build_timeline_figure(snapshot_rows)


def render_pass_through_table(
    pass_through_rows: Optional[List[dict]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    columns = ["window", "account", "inflow", "outflow", "pass_through_ratio"]
    if not pass_through_rows:
        return [], [{"name": col, "id": col} for col in columns]

    rows = [{col: record.get(col) for col in columns} for record in pass_through_rows]
    return rows, [{"name": col, "id": col} for col in columns]
