import pandas as pd

from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store
from src.pipeline import GraphPipeline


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

    # versioned snapshot + run history, not just the "latest" tables
    assert pipeline.run_id is not None
    versioned_edges = sqlite_store.read_table(db_paths.db_url, f"edges{pipeline.run_id}")
    assert len(versioned_edges) == 3

    runs = sqlite_store.read_table(db_paths.db_url, db_paths.pipeline_runs_table)
    assert len(runs) == 1
    assert runs.iloc[0]["run_id"] == pipeline.run_id
    assert runs.iloc[0]["raw_rows"] == 3


def test_pipeline_run_twice_appends_a_second_run_history_row(tmp_path):
    db_paths = DBPaths(data_dir=tmp_path, db_filename="graph.db", raw_data_table="raw")
    raw = pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "amount": [1]})
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    model_params = ModelParams(
        source="payer", target="beneficiary", calc_field="amount", sort_by="count",
    )

    first_run = GraphPipeline(db_paths, model_params)
    first_run.run()
    second_run = GraphPipeline(db_paths, model_params)
    second_run.run()

    runs = sqlite_store.read_table(db_paths.db_url, db_paths.pipeline_runs_table)
    assert len(runs) == 2
    assert first_run.run_id != second_run.run_id
    # both versioned snapshots survive - neither run overwrote the other's.
    sqlite_store.read_table(db_paths.db_url, f"{db_paths.edge_data_table}{first_run.run_id}")
    sqlite_store.read_table(db_paths.db_url, f"{db_paths.edge_data_table}{second_run.run_id}")


def test_pipeline_run_is_idempotent(tmp_path):
    db_paths = DBPaths(data_dir=tmp_path, db_filename="graph.db", raw_data_table="raw")
    raw = pd.DataFrame({"payer": ["A"], "beneficiary": ["B"], "amount": [1]})
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)

    model_params = ModelParams(
        source="payer", target="beneficiary", calc_field="amount", sort_by="count",
    )
    pipeline = GraphPipeline(db_paths, model_params)

    pipeline.run()
    pipeline.run()  # second call should be a no-op, not re-raise or re-run

    assert pipeline.stages.complete
