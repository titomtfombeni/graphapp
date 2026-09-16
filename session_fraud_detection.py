"""Orchestrates the raw-transactions -> edge/node tables -> SQLite pipeline.

This is the only place that sequences pipeline stages; it contains no
analysis logic itself - that lives in ``src.ingestion``, ``src.transforms``
and ``src.graphs``. Graph construction/analytics are called directly from
those packages by whichever layer needs them (API, viz, notebooks) rather
than being proxied through here.
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd

import view_fraud_detection as view
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store
from src.transforms.edges import build_edge_table
from src.transforms.nodes import build_node_table


@dataclass
class PipelineStages:
    raw_data_loaded: bool = False
    edge_table_built: bool = False
    node_table_built: bool = False
    tables_written: bool = False

    @property
    def complete(self) -> bool:
        return (
            self.raw_data_loaded
            and self.edge_table_built
            and self.node_table_built
            and self.tables_written
        )


class GraphPipeline:
    """Builds the edge/node summary tables and persists them back to SQLite."""

    def __init__(self, db_paths: DBPaths, model_params: ModelParams):
        self.db_paths = db_paths
        self.model_params = model_params
        self.stages = PipelineStages()
        self.view = view.View()

        self.raw_data: Optional[pd.DataFrame] = None
        self.edge_table: Optional[pd.DataFrame] = None
        self.node_table: Optional[pd.DataFrame] = None

    def run(self) -> None:
        """Run every stage that hasn't already completed, in order."""
        if self.stages.complete:
            return
        self._load_raw_data()
        self._build_edge_table()
        self._build_node_table()
        self._write_tables()

    def _load_raw_data(self) -> None:
        if self.stages.raw_data_loaded:
            return
        self._log_stage("Reading in the modelling data", run=lambda: self._read_raw_data())
        self.stages.raw_data_loaded = True

    def _read_raw_data(self) -> None:
        self.raw_data = sqlite_store.read_table(
            self.db_paths.db_url, self.db_paths.raw_data_table, self.db_paths.max_rows
        )

    def _build_edge_table(self) -> None:
        if self.stages.edge_table_built or not self.stages.raw_data_loaded:
            return
        self._log_stage(
            "Building up edge table",
            run=lambda: setattr(
                self, "edge_table", build_edge_table(self.raw_data, self.model_params)
            ),
        )
        self.stages.edge_table_built = True

    def _build_node_table(self) -> None:
        if self.stages.node_table_built or not self.stages.raw_data_loaded:
            return
        self._log_stage(
            "Building up node table",
            run=lambda: setattr(
                self, "node_table", build_node_table(self.raw_data, self.model_params)
            ),
        )
        self.stages.node_table_built = True

    def _write_tables(self) -> None:
        if self.stages.tables_written or not self.stages.edge_table_built:
            return

        def _write() -> None:
            sqlite_store.write_table(
                self.edge_table, self.db_paths.db_url, self.db_paths.edge_data_table
            )
            sqlite_store.write_table(
                self.node_table, self.db_paths.db_url, self.db_paths.node_data_table
            )

        self._log_stage("Writing graph data to database", run=_write)
        self.stages.tables_written = True

    def _log_stage(self, message: str, run) -> None:
        self.view.showrunmsg(message, 0)
        run()
        self.view.showrunmsg(f"DONE: {message}", 5)
