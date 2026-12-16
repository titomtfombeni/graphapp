"""Orchestrates the TPRM CSV -> dependency edge/node tables -> SQLite pipeline.

Mirrors ``src.pipeline.GraphPipeline``: sequences stages only, persists both
"latest" and timestamped versioned snapshots, and logs every run to
``tprm_pipeline_runs``.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

from src.common.timing import timestamp_suffix
from src.config import TPRMConfig
from src.ingestion import sqlite_store
from src.ingestion.tprm_store import TPRMDataset, load_tprm_csvs, write_tprm_dataset
from src.transforms.tprm import build_tprm_edge_table, build_tprm_node_table

logger = logging.getLogger(__name__)


@dataclass
class TPRMPipelineStages:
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


class TPRMPipeline:
    """Ingests TPRM CSV feeds, builds dependency graph tables, and writes versioned snapshots."""

    def __init__(self, config: TPRMConfig):
        self.config = config
        self.stages = TPRMPipelineStages()

        self.dataset: Optional[TPRMDataset] = None
        self.edge_table: Optional[pd.DataFrame] = None
        self.node_table: Optional[pd.DataFrame] = None
        self.run_id: Optional[str] = None

    def run(self) -> None:
        """Run every incomplete stage in order."""
        if self.stages.complete:
            return
        self._load_raw_data()
        self._build_edge_table()
        self._build_node_table()
        self._write_tables()

    def _load_raw_data(self) -> None:
        if self.stages.raw_data_loaded:
            return
        self._log_stage(
            "Loading raw TPRM CSV tables",
            run=lambda: setattr(self, "dataset", load_tprm_csvs(self.config.data_dir)),
        )
        self.stages.raw_data_loaded = True

    def _build_edge_table(self) -> None:
        if self.stages.edge_table_built or not self.stages.raw_data_loaded:
            return
        assert self.dataset is not None
        ds = self.dataset
        self._log_stage(
            "Building TPRM dependency edge table",
            run=lambda: setattr(
                self,
                "edge_table",
                build_tprm_edge_table(ds.dependencies, ds.vendors, ds.fourth_parties),
            ),
        )
        self.stages.edge_table_built = True

    def _build_node_table(self) -> None:
        if self.stages.node_table_built or not self.stages.raw_data_loaded:
            return
        assert self.dataset is not None
        ds = self.dataset
        self._log_stage(
            "Building TPRM unified node table",
            run=lambda: setattr(
                self,
                "node_table",
                build_tprm_node_table(
                    ds.vendors, ds.fourth_parties, ds.dependencies, ds.events, ds.transactions
                ),
            ),
        )
        self.stages.node_table_built = True

    def _write_tables(self) -> None:
        if self.stages.tables_written or not self.stages.edge_table_built:
            return
        self._log_stage("Writing TPRM graph data to SQLite", run=self._write_versioned_tables)
        self.stages.tables_written = True

    def _write_versioned_tables(self) -> None:
        assert self.dataset is not None
        assert self.edge_table is not None
        assert self.node_table is not None

        write_tprm_dataset(self.dataset, self.config)

        self.run_id = f"{timestamp_suffix()}_{uuid.uuid4().hex[:6]}"
        versioned_edge_table = f"{self.config.edge_data_table}{self.run_id}"
        versioned_node_table = f"{self.config.node_data_table}{self.run_id}"

        sqlite_store.write_table(self.edge_table, self.config.db_url, self.config.edge_data_table)
        sqlite_store.write_table(self.node_table, self.config.db_url, self.config.node_data_table)
        sqlite_store.write_table(self.edge_table, self.config.db_url, versioned_edge_table)
        sqlite_store.write_table(self.node_table, self.config.db_url, versioned_node_table)

        run_record = pd.DataFrame(
            [
                {
                    "run_id": self.run_id,
                    "ran_at": datetime.now().isoformat(timespec="seconds"),
                    "vendor_rows": len(self.dataset.vendors),
                    "fourth_party_rows": len(self.dataset.fourth_parties),
                    "edge_rows": len(self.edge_table),
                    "node_rows": len(self.node_table),
                    "edge_table": versioned_edge_table,
                    "node_table": versioned_node_table,
                }
            ]
        )
        sqlite_store.append_table(
            run_record, self.config.db_url, self.config.pipeline_runs_table
        )

    def _log_stage(self, message: str, run) -> None:
        logger.info(message)
        run()
        logger.info("DONE: %s", message)
