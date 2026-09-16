"""Load a NetworkX graph from the persisted edge/node tables.

Shared by the API and viz layers so both build the graph the same way,
straight from whatever the pipeline last wrote to SQLite.
"""

import sqlite3

import networkx as nx
import pandas as pd

from src.config import DBPaths, ModelParams
from src.graphs.construction import build_graph
from src.ingestion import sqlite_store

DEFAULT_NODE_TYPE = "account"


class GraphNotBuiltError(RuntimeError):
    """The edge/node tables required to build a graph do not exist yet."""


def load_graph_from_store(
    db_paths: DBPaths, model_params: ModelParams, node_type: str = DEFAULT_NODE_TYPE
) -> nx.Graph:
    """Read the edge/node tables and build the graph.

    Requires the pipeline to have run at least once (see
    ``src.pipeline.GraphPipeline``); raises ``GraphNotBuiltError`` otherwise.
    """
    try:
        edge_table = sqlite_store.read_table(
            db_paths.db_url, db_paths.edge_data_table, db_paths.max_rows
        )
        node_table = sqlite_store.read_table(
            db_paths.db_url, db_paths.node_data_table, db_paths.max_rows
        )
    except (sqlite3.OperationalError, pd.errors.DatabaseError) as exc:
        raise GraphNotBuiltError(
            "Edge/node tables not found - run the pipeline first."
        ) from exc

    return build_graph(
        edge_table, node_table, model_params.source, model_params.target,
        model_params.nodes_col, node_type,
    )
