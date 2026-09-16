import pandas as pd

from src.transforms.entity_resolution import find_candidate_duplicate_pairs, name_transaction_counts


def test_find_candidate_duplicate_pairs_finds_reordered_names():
    names = ["John Smith", "Smith John", "Totally Different Corp"]
    pairs = find_candidate_duplicate_pairs(names, threshold=90)

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert {row["name_a"], row["name_b"]} == {"John Smith", "Smith John"}
    assert row["similarity"] == 100.0


def test_find_candidate_duplicate_pairs_respects_threshold():
    names = ["ACME Corp", "ACME Corpp", "Totally Unrelated Name"]
    loose = find_candidate_duplicate_pairs(names, threshold=80)
    strict = find_candidate_duplicate_pairs(names, threshold=99.9)

    assert len(loose) == 1
    assert len(strict) == 0


def test_find_candidate_duplicate_pairs_deduplicates_input_names():
    names = ["ACME Corp", "ACME Corp", "Unrelated"]
    pairs = find_candidate_duplicate_pairs(names, threshold=90)
    assert len(pairs) == 0  # exact duplicates are collapsed before pairing, not "found"


def test_find_candidate_duplicate_pairs_empty_and_single_name():
    assert find_candidate_duplicate_pairs([], threshold=90).empty
    assert find_candidate_duplicate_pairs(["Solo"], threshold=90).empty


def test_find_candidate_duplicate_pairs_sorted_by_similarity_descending():
    names = ["AAA Corp", "AAA Corpp", "AAA Corpx"]
    pairs = find_candidate_duplicate_pairs(names, threshold=50)
    assert pairs["similarity"].is_monotonic_decreasing


def test_name_transaction_counts_combines_source_and_target():
    data = pd.DataFrame(
        {"payer": ["A", "A", "B"], "beneficiary": ["B", "C", "A"]}
    )
    counts = name_transaction_counts(data, "payer", "beneficiary")
    assert counts["A"] == 3  # 2x payer, 1x beneficiary
    assert counts["B"] == 2
    assert counts["C"] == 1
