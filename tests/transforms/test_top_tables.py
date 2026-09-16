import pandas as pd

from src.transforms.top_tables import top_n_by_m_neighbours, top_n_for_value


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": ["A", "A", "A", "B"],
            "target": ["X", "Y", "Z", "X"],
            "score": [30, 20, 10, 5],
        }
    )


def test_top_n_for_value_ranks_and_filters():
    result = top_n_for_value(_data(), "source", "A", "score", top_n=2)
    assert list(result["target"]) == ["X", "Y"]


def test_top_n_by_m_neighbours_expands_each_top_n_result():
    result = top_n_by_m_neighbours(
        _data(), source_field="source", source_value="A", rank_field="score",
        target_field="target", top_n=1, top_m=5,
    )
    # top-1 counterparty of A is X; X's own top rows (as target) come back
    assert set(result["target"]) == {"X"}
