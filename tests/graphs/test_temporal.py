import pandas as pd

from src.config import ModelParams
from src.graphs.temporal import (
    build_temporal_graphs,
    detect_pass_through_accounts,
    pass_through_history,
    snapshot_summary_table,
)


def _params() -> ModelParams:
    return ModelParams(
        source="payer", target="beneficiary", calc_field="amount", sort_by="count",
        nodes_col="account",
    )


def test_build_temporal_graphs_one_graph_per_window():
    windows = {
        "2023-01": pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "amount": [100.0]}),
        "2023-02": pd.DataFrame(
            {"payer": ["A", "B"], "beneficiary": ["B", "C"], "amount": [50.0, 25.0]}
        ),
    }
    graphs = build_temporal_graphs(windows, _params())

    assert set(graphs.keys()) == {"2023-01", "2023-02"}
    assert set(graphs["2023-01"].nodes) == {"A", "B"}
    assert set(graphs["2023-02"].nodes) == {"A", "B", "C"}


def test_build_temporal_graphs_skips_empty_windows():
    windows = {
        "2023-01": pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "amount": [1.0]}),
        "2023-02": pd.DataFrame(columns=["payer", "beneficiary", "amount"]),
    }
    graphs = build_temporal_graphs(windows, _params())
    assert set(graphs.keys()) == {"2023-01"}


def test_snapshot_summary_table_reports_counts_and_density():
    windows = {
        "2023-01": pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "amount": [1.0]}),
        "2023-02": pd.DataFrame(
            {"payer": ["A", "B"], "beneficiary": ["B", "C"], "amount": [1.0, 1.0]}
        ),
    }
    graphs = build_temporal_graphs(windows, _params())
    summary = snapshot_summary_table(graphs)

    assert list(summary["window"]) == ["2023-01", "2023-02"]
    assert list(summary["node_count"]) == [2, 3]
    assert list(summary["edge_count"]) == [1, 2]


def test_detect_pass_through_accounts_flags_equal_in_and_out():
    # B receives 100 from A and immediately sends 100 on to C: a pass-through.
    # A only sends; C only receives; neither is a pass-through.
    window_data = pd.DataFrame(
        {
            "payer": ["A", "B"],
            "beneficiary": ["B", "C"],
            "amount": [100.0, 100.0],
        }
    )
    result = detect_pass_through_accounts(window_data, _params()).set_index("account")

    assert result.loc["B", "is_pass_through"] == True  # noqa: E712
    assert result.loc["B", "pass_through_ratio"] == 1.0
    assert result.loc["A", "is_pass_through"] == False  # noqa: E712
    assert result.loc["C", "is_pass_through"] == False  # noqa: E712


def test_detect_pass_through_accounts_respects_tolerance():
    # B receives 100, sends only 50 onward - not a pass-through at tight tolerance.
    window_data = pd.DataFrame(
        {"payer": ["A", "B"], "beneficiary": ["B", "C"], "amount": [100.0, 50.0]}
    )
    tight = detect_pass_through_accounts(window_data, _params(), tolerance=0.01)
    loose = detect_pass_through_accounts(window_data, _params(), tolerance=0.6)

    assert bool(tight.set_index("account").loc["B", "is_pass_through"]) is False
    assert bool(loose.set_index("account").loc["B", "is_pass_through"]) is True


def test_pass_through_history_includes_unflagged_rows_and_window_labels():
    windows = {
        # B is a perfect pass-through in January...
        "2023-01": pd.DataFrame(
            {"payer": ["A", "B"], "beneficiary": ["B", "C"], "amount": [100.0, 100.0]}
        ),
        # ...but only sends in February, no matching inflow.
        "2023-02": pd.DataFrame({"payer": ["B"], "beneficiary": ["D"], "amount": [50.0]}),
    }
    history = pass_through_history(windows, _params())

    assert set(history["window"]) == {"2023-01", "2023-02"}
    b_rows = history[history["account"] == "B"].set_index("window")
    assert bool(b_rows.loc["2023-01", "is_pass_through"]) is True
    assert bool(b_rows.loc["2023-02", "is_pass_through"]) is False


def test_pass_through_history_empty_windows():
    history = pass_through_history({}, _params())
    assert list(history.columns) == [
        "window", "account", "inflow", "outflow", "pass_through_ratio", "is_pass_through",
    ]
    assert len(history) == 0
