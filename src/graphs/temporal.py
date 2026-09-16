"""Graph snapshots over time, and within-window behavioural signals.

A single static graph throws away *when* transactions happened. Building
one graph per time window lets structuring (many small transactions in a
burst) and layering (funds routed through several accounts quickly) show
up as patterns across windows instead of disappearing into an aggregate.
"""

from typing import Dict

import networkx as nx
import pandas as pd

from src.config import ModelParams
from src.graphs.construction import build_graph
from src.transforms.edges import build_edge_table
from src.transforms.nodes import build_node_table

DEFAULT_NODE_TYPE = "account"


def build_temporal_graphs(
    windows: Dict[str, pd.DataFrame], model_params: ModelParams, node_type: str = DEFAULT_NODE_TYPE
) -> Dict[str, nx.Graph]:
    """Build one graph per time window from that window's raw transactions.

    Empty windows are skipped.
    """
    graphs: Dict[str, nx.Graph] = {}
    for label, window_data in windows.items():
        if window_data.empty:
            continue
        edge_table = build_edge_table(window_data, model_params)
        node_table = build_node_table(window_data, model_params)
        graphs[label] = build_graph(
            edge_table, node_table, model_params.source, model_params.target,
            model_params.nodes_col, node_type,
        )
    return graphs


def snapshot_summary_table(graphs: Dict[str, nx.Graph]) -> pd.DataFrame:
    """Node/edge counts and density per time window - the data for a timeline chart."""
    rows = [
        {
            "window": label,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "density": nx.density(graph),
        }
        for label, graph in graphs.items()
    ]
    columns = ["window", "node_count", "edge_count", "density"]
    return pd.DataFrame(rows, columns=columns).sort_values("window").reset_index(drop=True)


def detect_pass_through_accounts(
    window_data: pd.DataFrame, model_params: ModelParams, tolerance: float = 0.1
) -> pd.DataFrame:
    """Flag accounts whose inflow and outflow within the window are nearly
    equal - funds passing straight through rather than accumulating, a
    classic layering/mule-account signal.

    ``pass_through_ratio`` is 1.0 for inflow == outflow and 0.0 when an
    account only ever sends or only ever receives; an account is flagged
    when that ratio is within ``tolerance`` of 1.0 and both flows are non-zero.
    """
    inflow = window_data.groupby(model_params.target)[model_params.calc_field].sum()
    outflow = window_data.groupby(model_params.source)[model_params.calc_field].sum()

    accounts = sorted(set(inflow.index) | set(outflow.index))
    inflow = inflow.reindex(accounts, fill_value=0.0)
    outflow = outflow.reindex(accounts, fill_value=0.0)

    larger_flow = pd.concat([inflow, outflow], axis=1).max(axis=1).replace(0, 1)
    pass_through_ratio = 1 - (inflow - outflow).abs() / larger_flow

    result = pd.DataFrame(
        {
            "account": accounts,
            "inflow": inflow.values,
            "outflow": outflow.values,
            "pass_through_ratio": pass_through_ratio.values,
        }
    )
    result["is_pass_through"] = (
        (result["pass_through_ratio"] >= 1 - tolerance)
        & (result["inflow"] > 0)
        & (result["outflow"] > 0)
    )
    return result.sort_values("pass_through_ratio", ascending=False).reset_index(drop=True)


_PASS_THROUGH_HISTORY_COLUMNS = [
    "window", "account", "inflow", "outflow", "pass_through_ratio", "is_pass_through",
]


def pass_through_history(
    windows: Dict[str, pd.DataFrame], model_params: ModelParams, tolerance: float = 0.1
) -> pd.DataFrame:
    """Pass-through detection for every account in every window (flagged or
    not) - the full history needed to compute how *often* an account behaves
    as a pass-through, not just whether it ever did once. See
    ``src.models.risk_scoring.pass_through_frequency``.
    """
    frames = []
    for label, window_data in windows.items():
        result = detect_pass_through_accounts(window_data, model_params, tolerance)
        result.insert(0, "window", label)
        frames.append(result)

    if not frames:
        return pd.DataFrame(columns=_PASS_THROUGH_HISTORY_COLUMNS)
    return pd.concat(frames, ignore_index=True)
