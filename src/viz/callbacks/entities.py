"""Thin callbacks for the duplicate-entity review card."""

from typing import Any, Dict, List, Optional, Tuple

from src.graphs.entity_resolution import choose_canonical_names, cluster_duplicate_candidates
from src.ingestion import sqlite_store
from src.transforms.entity_resolution import find_candidate_duplicate_pairs, name_transaction_counts
from src.viz.callbacks.shared import get_settings

_COLUMNS = ["name", "canonical_name", "cluster_id", "cluster_size", "transaction_count"]


def load_duplicates(n_clicks: Optional[int], threshold: float) -> List[dict]:
    """Find candidate duplicate names in the raw transaction data (not the
    aggregate tables) so this works even before the pipeline has run."""
    db_paths, model_params = get_settings()
    raw_data = sqlite_store.read_table(db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows)
    names = set(raw_data[model_params.source]) | set(raw_data[model_params.target])

    pairs = find_candidate_duplicate_pairs(sorted(names), threshold=threshold)
    clustered = cluster_duplicate_candidates(pairs)

    frequencies = name_transaction_counts(raw_data, model_params.source, model_params.target)
    with_canonical = choose_canonical_names(clustered, frequencies)
    with_canonical["transaction_count"] = (
        with_canonical["name"].map(frequencies).fillna(0).astype(int)
    )
    return with_canonical.to_dict(orient="records")


def render_duplicates_table(
    rows: Optional[List[dict]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    columns = [{"name": col, "id": col} for col in _COLUMNS]
    if not rows:
        return [], columns
    return [{col: record.get(col) for col in _COLUMNS} for record in rows], columns
