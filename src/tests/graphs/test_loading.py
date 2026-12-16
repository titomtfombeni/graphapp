import pandas as pd
import pytest

from src.config import DBPaths, ModelParams
from src.graphs.loading import GraphNotBuiltError, load_graph_from_store
from src.ingestion import sqlite_store


def _params() -> ModelParams:
    return ModelParams(source="payer", target="beneficiary", calc_field="amount", sort_by="count")


def test_load_graph_from_store_raises_clear_error_when_missing(tmp_path):
    db_paths = DBPaths(data_dir=tmp_path, db_filename="empty.db")
    with pytest.raises(GraphNotBuiltError):
        load_graph_from_store(db_paths, _params())


def test_load_graph_from_store_builds_graph_from_tables(tmp_path):
    db_paths = DBPaths(data_dir=tmp_path, db_filename="graph.db")
    edge_table = pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "count": [1]})
    node_table = pd.DataFrame({"transactors": ["A", "B"], "count": [1, 1]})
    sqlite_store.write_table(edge_table, db_paths.db_url, db_paths.edge_data_table)
    sqlite_store.write_table(node_table, db_paths.db_url, db_paths.node_data_table)

    graph = load_graph_from_store(db_paths, _params())
    assert set(graph.nodes) == {"A", "B"}
    assert set(graph.edges) == {("A", "B")}
