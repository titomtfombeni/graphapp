from typing import List

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_db_paths, get_model_params
from src.api.schemas.entities import DuplicateCandidate, duplicate_candidates_from_frame
from src.config import DBPaths, ModelParams
from src.graphs.entity_resolution import choose_canonical_names, cluster_duplicate_candidates
from src.ingestion import sqlite_store
from src.transforms.entity_resolution import find_candidate_duplicate_pairs, name_transaction_counts

router = APIRouter(prefix="/entities", tags=["entities"])


# Plain `def`: fuzzy string matching is CPU-bound, dispatched to the thread
# pool rather than blocking the event loop. This is a *review* endpoint -
# candidates are for a human to confirm, never auto-merged.
@router.get("/duplicates", response_model=List[DuplicateCandidate])
def get_duplicate_candidates(
    threshold: float = Query(
        90.0, ge=0, le=100, description="Minimum name-similarity score (0-100)"
    ),
    db_paths: DBPaths = Depends(get_db_paths),
    model_params: ModelParams = Depends(get_model_params),
) -> List[DuplicateCandidate]:
    raw_data = sqlite_store.read_table(
        db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows
    )
    names = set(raw_data[model_params.source]) | set(raw_data[model_params.target])

    pairs = find_candidate_duplicate_pairs(sorted(names), threshold=threshold)
    clustered = cluster_duplicate_candidates(pairs)

    frequencies = name_transaction_counts(raw_data, model_params.source, model_params.target)
    with_canonical = choose_canonical_names(clustered, frequencies)
    with_canonical["transaction_count"] = (
        with_canonical["name"].map(frequencies).fillna(0).astype(int)
    )

    return duplicate_candidates_from_frame(with_canonical)
