"""Orchestrates the raw-transactions -> edge/node tables -> SQLite pipeline.

This is the only place that sequences pipeline stages; it contains no
analysis logic itself - that lives in ``src.ingestion``, ``src.transforms``
and ``src.graphs``. Graph construction/analytics are called directly from
those packages by whichever layer needs them (API, viz, notebooks) rather
than being proxied through here.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

from src.common.timing import timestamp_suffix
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store
from src.transforms.edges import build_edge_table
from src.transforms.nodes import build_node_table

logger = logging.getLogger(__name__)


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
    """Builds the edge/node summary tables and persists them back to SQLite.

    Each run is versioned: alongside the "latest" ``edge_data``/``node_data``
    tables that everything else reads, a timestamped snapshot of each is
    kept (``edge_data_<run_id>``/``node_data_<run_id>``) and logged to
    ``pipeline_runs`` - so a run never silently discards the previous one's
    output, and past runs stay inspectable. This trades disk space for that
    audit trail; a long-lived deployment would want a retention/pruning
    policy on top, which is out of scope here.
    """

    def __init__(self, db_paths: DBPaths, model_params: ModelParams):
        self.db_paths = db_paths
        self.model_params = model_params
        self.stages = PipelineStages()

        self.raw_data: Optional[pd.DataFrame] = None
        self.edge_table: Optional[pd.DataFrame] = None
        self.node_table: Optional[pd.DataFrame] = None
        self.run_id: Optional[str] = None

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
        self._log_stage("Reading in the modelling data", run=self._read_raw_data)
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
        self._log_stage("Writing graph data to database", run=self._write_versioned_tables)
        self.stages.tables_written = True

    def _write_versioned_tables(self) -> None:
        # Only called after _build_edge_table/_build_node_table have run, so
        # these are always populated here - asserted (not just assumed) so
        # both the type checker and a future refactor that breaks the
        # sequencing fail loudly instead of hitting a confusing None deeper in
        # pandas/sqlite.
        assert self.raw_data is not None
        assert self.edge_table is not None
        assert self.node_table is not None

        # timestamp_suffix() alone is only second-precision - two runs within
        # the same second would collide and silently overwrite each other's
        # "versioned" snapshot, exactly what versioning exists to prevent.
        self.run_id = f"{timestamp_suffix()}_{uuid.uuid4().hex[:6]}"
        versioned_edge_table = f"{self.db_paths.edge_data_table}{self.run_id}"
        versioned_node_table = f"{self.db_paths.node_data_table}{self.run_id}"

        # "Latest" tables everything else reads.
        sqlite_store.write_table(
            self.edge_table, self.db_paths.db_url, self.db_paths.edge_data_table
        )
        sqlite_store.write_table(
            self.node_table, self.db_paths.db_url, self.db_paths.node_data_table
        )

        # Timestamped snapshots - never overwritten, kept for audit/history.
        sqlite_store.write_table(self.edge_table, self.db_paths.db_url, versioned_edge_table)
        sqlite_store.write_table(self.node_table, self.db_paths.db_url, versioned_node_table)

        run_record = pd.DataFrame(
            [
                {
                    "run_id": self.run_id,
                    "ran_at": datetime.now().isoformat(timespec="seconds"),
                    "raw_rows": len(self.raw_data),
                    "edge_rows": len(self.edge_table),
                    "node_rows": len(self.node_table),
                    "edge_table": versioned_edge_table,
                    "node_table": versioned_node_table,
                }
            ]
        )
        sqlite_store.append_table(
            run_record, self.db_paths.db_url, self.db_paths.pipeline_runs_table
        )

    def _log_stage(self, message: str, run) -> None:
        logger.info(message)
        run()
        logger.info("DONE: %s", message)
