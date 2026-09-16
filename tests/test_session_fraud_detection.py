import pandas as pd

from session_fraud_detection import GraphPipeline
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store


def test_pipeline_builds_and_persists_edge_and_node_tables(tmp_path):
    db_paths = DBPaths(
        data_dir=tmp_path,
        db_filename="graph.db",
        raw_data_table="raw",
        edge_data_table="edges",
        node_data_table="nodes",
    )
    raw = pd.DataFrame(
        {
            "payer": ["A", "A", "B"],
            "beneficiary": ["B", "C", "A"],
            "amount": [100, 50, 10],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)

    model_params = ModelParams(
        source="payer", target="beneficiary", calc_field="amount", sort_by="count",
        nodes_col="account",
    )

    pipeline = GraphPipeline(db_paths, model_params)
    pipeline.run()

    assert pipeline.stages.complete
    assert len(pipeline.edge_table) == 3
    assert len(pipeline.node_table) == 3

    persisted_edges = sqlite_store.read_table(db_paths.db_url, "edges")
    assert len(persisted_edges) == 3


def test_pipeline_run_is_idempotent(tmp_path):
    db_paths = DBPaths(data_dir=tmp_path, db_filename="graph.db", raw_data_table="raw")
    raw = pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "amount": [1]})
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)

    model_params = ModelParams(source="payer", target="beneficiary", calc_field="amount", sort_by="count")
    pipeline = GraphPipeline(db_paths, model_params)

    pipeline.run()
    pipeline.run()  # second call should be a no-op, not re-raise or re-run

    assert pipeline.stages.complete
