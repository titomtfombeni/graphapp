import pandas as pd

from src.graphs.entity_resolution import (
    build_similarity_graph,
    choose_canonical_names,
    cluster_duplicate_candidates,
)


def _candidate_pairs() -> pd.DataFrame:
    # A-B-C form one cluster (transitively linked via B); D-E form another.
    return pd.DataFrame(
        {
            "name_a": ["A", "B", "D"],
            "name_b": ["B", "C", "E"],
            "similarity": [95.0, 92.0, 99.0],
        }
    )


def test_build_similarity_graph_has_weighted_edges():
    graph = build_similarity_graph(_candidate_pairs())
    assert graph["A"]["B"]["weight"] == 95.0
    assert set(graph.nodes) == {"A", "B", "C", "D", "E"}


def test_cluster_duplicate_candidates_groups_transitively_linked_names():
    clustered = cluster_duplicate_candidates(_candidate_pairs())

    abc_cluster = clustered[clustered["name"].isin(["A", "B", "C"])]
    de_cluster = clustered[clustered["name"].isin(["D", "E"])]

    assert abc_cluster["cluster_id"].nunique() == 1
    assert de_cluster["cluster_id"].nunique() == 1
    assert abc_cluster["cluster_id"].iloc[0] != de_cluster["cluster_id"].iloc[0]
    assert (abc_cluster["cluster_size"] == 3).all()
    assert (de_cluster["cluster_size"] == 2).all()


def test_cluster_duplicate_candidates_empty_input():
    result = cluster_duplicate_candidates(pd.DataFrame(columns=["name_a", "name_b", "similarity"]))
    assert list(result.columns) == ["name", "cluster_id", "cluster_size"]
    assert result.empty


def test_choose_canonical_names_picks_most_frequent_spelling():
    clustered = cluster_duplicate_candidates(_candidate_pairs())
    frequencies = pd.Series({"A": 1, "B": 50, "C": 2, "D": 1, "E": 1})

    with_canonical = choose_canonical_names(clustered, frequencies)
    abc = with_canonical[with_canonical["name"].isin(["A", "B", "C"])]
    assert (abc["canonical_name"] == "B").all()


def test_choose_canonical_names_empty_input():
    result = choose_canonical_names(
        pd.DataFrame(columns=["name", "cluster_id", "cluster_size"]), pd.Series(dtype=float)
    )
    assert "canonical_name" in result.columns
    assert result.empty
