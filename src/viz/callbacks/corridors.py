"""Thin callbacks for the jurisdiction-corridor Sankey card."""

from typing import List, Optional

import pandas as pd

from src.ingestion import sqlite_store
from src.transforms.corridors import corridor_summary
from src.viz.callbacks.shared import get_settings
from src.viz.figures import build_corridor_sankey_figure, empty_figure


def load_corridors(n_clicks: Optional[int]) -> List[dict]:
    """Reads raw transactions directly, so this works even before the
    pipeline has run - there is no per-corridor aggregate table."""
    db_paths, model_params = get_settings()
    raw_data = sqlite_store.read_table(db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows)
    summary = corridor_summary(
        raw_data, model_params.source_region, model_params.target_region, model_params.calc_field
    )
    return summary.to_dict(orient="records")


def render_corridor_sankey(rows: Optional[List[dict]], value_field: str):
    if not rows:
        return empty_figure('Click "Load corridors"')
    return build_corridor_sankey_figure(pd.DataFrame(rows), value_field=value_field)
