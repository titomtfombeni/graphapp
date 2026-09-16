"""Fuzzy name-similarity scoring for entity resolution.

Pure functions only - no graph construction here (see
``src.graphs.entity_resolution`` for clustering candidate pairs into
duplicate groups via connected components).
"""

from typing import Sequence

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

DEFAULT_SCORER = fuzz.token_sort_ratio


def find_candidate_duplicate_pairs(
    names: Sequence[str], threshold: float = 90.0, scorer=DEFAULT_SCORER
) -> pd.DataFrame:
    """All unordered pairs of distinct names scoring >= ``threshold`` on ``scorer``.

    ``token_sort_ratio`` (the default) ignores word order, so "Smith John"
    and "John Smith" score 100 - useful because name fields aren't always
    consistently ordered (first/last name swaps, legal-suffix placement).
    Every pair here is a *candidate* - a human should confirm before treating
    two names as the same entity, since a wrong merge can hide activity or
    wrongly conflate two distinct parties.
    """
    unique_names = list(dict.fromkeys(names))
    if len(unique_names) < 2:
        return pd.DataFrame(columns=["name_a", "name_b", "similarity"])

    scores = process.cdist(unique_names, unique_names, scorer=scorer, score_cutoff=threshold)
    upper_i, upper_j = np.triu_indices(len(unique_names), k=1)
    above_threshold = scores[upper_i, upper_j] >= threshold
    matched_i, matched_j = upper_i[above_threshold], upper_j[above_threshold]

    return pd.DataFrame(
        {
            "name_a": [unique_names[i] for i in matched_i],
            "name_b": [unique_names[j] for j in matched_j],
            "similarity": scores[matched_i, matched_j].astype(float),
        }
    ).sort_values("similarity", ascending=False).reset_index(drop=True)


def name_transaction_counts(data: pd.DataFrame, source: str, target: str) -> pd.Series:
    """How many transactions each name appears in (as either source or target) -
    used to pick the most frequently-used spelling as a cluster's canonical name."""
    return pd.concat([data[source], data[target]]).value_counts()
