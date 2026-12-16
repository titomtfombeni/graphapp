"""Leakage-safe bipartite edge splitting and negative sampling for link prediction.

In graph learning, message-passing MUST use only ``train_pos`` edges. Validation
and test positive edges are completely withheld from the adjacency matrix, and
negative pairs are sampled strictly from non-existent ``(vendor, fourth_party)``
pairs so evaluation never leaks ground truth.
"""

from dataclasses import dataclass
from typing import Set, Tuple

import numpy as np


@dataclass
class BipartiteEdgeSplit:
    """Train/validation/test positive and negative bipartite edge splits."""

    train_pos: np.ndarray  # shape (E_train, 2)
    val_pos: np.ndarray  # shape (E_val, 2)
    val_neg: np.ndarray  # shape (E_val * neg_ratio, 2)
    test_pos: np.ndarray  # shape (E_test, 2)
    test_neg: np.ndarray  # shape (E_test * neg_ratio, 2)


def sample_bipartite_negatives(
    num_vendors: int,
    num_fourth_parties: int,
    excluded_edges: Set[Tuple[int, int]],
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``num_samples`` unique non-edges ``(vendor_idx, fp_idx)``."""
    max_possible = num_vendors * num_fourth_parties - len(excluded_edges)
    target = min(num_samples, max(max_possible, 0))
    if target == 0:
        return np.zeros((0, 2), dtype=np.int64)

    chosen: Set[Tuple[int, int]] = set()
    # Vectorised rejection sampling for speed on both small and large graphs
    while len(chosen) < target:
        batch = max((target - len(chosen)) * 2, 64)
        v_cand = rng.integers(0, num_vendors, size=batch)
        f_cand = rng.integers(0, num_fourth_parties, size=batch)
        for v, f in zip(v_cand.tolist(), f_cand.tolist(), strict=True):
            pair = (v, f)
            if pair not in excluded_edges and pair not in chosen:
                chosen.add(pair)
                if len(chosen) == target:
                    break

    return np.array(sorted(chosen), dtype=np.int64)


def split_bipartite_edges(
    edges: np.ndarray,
    num_vendors: int,
    num_fourth_parties: int,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    neg_ratio: int = 1,
    seed: int = 42,
) -> BipartiteEdgeSplit:
    """Randomly split bipartite edges into disjoint train / val / test sets with negatives.

    Note for large timestamped production datasets: replace this random edge
    permutation with a chronological cutoff on ``edge_created_at`` so validation
    and test sets strictly evaluate future links formed after the training cutoff.
    """
    if not (0.0 < val_ratio < 1.0 and 0.0 < test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be in (0, 1) and sum to < 1")

    rng = np.random.default_rng(seed)
    n_edges = len(edges)
    perm = rng.permutation(n_edges)
    shuffled = edges[perm]

    n_test = max(1, int(round(n_edges * test_ratio))) if n_edges >= 3 else 0
    n_val = max(1, int(round(n_edges * val_ratio))) if n_edges >= 3 else 0
    n_train = max(n_edges - n_val - n_test, 0)

    train_pos = shuffled[:n_train]
    val_pos = shuffled[n_train : n_train + n_val]
    test_pos = shuffled[n_train + n_val :]

    all_pos_set: Set[Tuple[int, int]] = {(int(u), int(v)) for u, v in edges}
    val_neg = sample_bipartite_negatives(
        num_vendors, num_fourth_parties, all_pos_set, len(val_pos) * neg_ratio, rng
    )
    excluded_for_test = all_pos_set | {(int(u), int(v)) for u, v in val_neg}
    test_neg = sample_bipartite_negatives(
        num_vendors, num_fourth_parties, excluded_for_test, len(test_pos) * neg_ratio, rng
    )

    return BipartiteEdgeSplit(
        train_pos=train_pos,
        val_pos=val_pos,
        val_neg=val_neg,
        test_pos=test_pos,
        test_neg=test_neg,
    )
