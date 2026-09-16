import pandas as pd

from src.config import ModelParams
from src.transforms.nodes import build_node_table


def test_build_node_table_combines_source_and_target_activity():
    raw_data = pd.DataFrame(
        {
            "payer": ["A", "A", "B"],
            "beneficiary": ["B", "C", "A"],
            "amount": [100, 50, 10],
        }
    )
    params = ModelParams(
        source="payer", target="beneficiary", calc_field="amount", sort_by="count",
        nodes_col="account",
    )

    node_table = build_node_table(raw_data, params)
    node_table = node_table.set_index("account")

    # A: paid 150 (2 txns) as source, received 10 (1 txn) as target
    assert node_table.loc["A", "count_src"] == 2
    assert node_table.loc["A", "sum_src"] == 150
    assert node_table.loc["A", "count_tgt"] == 1
    assert node_table.loc["A", "sum_tgt"] == 10
    assert node_table.loc["A", "count"] == 3
    assert node_table.loc["A", "sum"] == 160
    assert node_table.loc["A", "ave"] == 160 / 3

    # C only ever appears as a target
    assert node_table.loc["C", "count_src"] == 0
    assert node_table.loc["C", "count_tgt"] == 1
