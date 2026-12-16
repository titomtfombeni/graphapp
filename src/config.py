"""Explicit, typed configuration for the graph analytics pipeline.

Replaces ad hoc dataclasses/globals with pydantic settings objects that can
still be overridden via environment variables (``GRAPHAPP_DB__*`` /
``GRAPHAPP_MODEL__*``) but default to the values the shipped SQLite database
actually uses.
"""

from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DATA_DIR = Path(__file__).resolve().parent / "data"


class DBPaths(BaseSettings):
    """Locations of the SQLite database and its tables."""

    model_config = SettingsConfigDict(env_prefix="GRAPHAPP_DB_")

    data_dir: Path = DATA_DIR
    db_filename: str = "network.db"
    raw_data_table: str = "amldata"
    edge_data_table: str = "edge_data"
    node_data_table: str = "node_data"
    pipeline_runs_table: str = "pipeline_runs"
    kri_history_table: str = "kri_history"
    max_rows: int = 10**16

    @property
    def db_url(self) -> Path:
        return self.data_dir / self.db_filename

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"


class ModelParams(BaseSettings):
    """Column names and thresholds used to build the edge/node graph tables."""

    model_config = SettingsConfigDict(env_prefix="GRAPHAPP_MODEL_")

    source: str = "payer_name_norm"
    target: str = "beneficiary_name_norm"
    calc_field: str = "amount_usd"
    sort_by: str = "count"
    nodes_col: str = "transactors"
    date_field: str = "date"
    source_region: str = "payer_jurisdiction"
    target_region: str = "beneficiary_jurisdiction"
    country_code_fields: List[str] = Field(
        default_factory=lambda: ["payer_bank_country", "beneficiary_bank_country"]
    )
    entity_type_fields: List[str] = Field(
        default_factory=lambda: ["payer_type", "beneficiary_type"]
    )
    agg_list: List[str] = Field(
        default_factory=lambda: ["count", "sum", "mean", "median", "max", "std"]
    )
    sum_percentiles: List[float] = Field(
        default_factory=lambda: [10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 98.0, 99.0]
    )
    count_percentiles: List[float] = Field(
        default_factory=lambda: [50, 75, 95, 98, 99.5]
    )


class TPRMConfig(BaseSettings):
    """Locations and table names for Third-Party Risk Management (TPRM) analytics."""

    model_config = SettingsConfigDict(env_prefix="GRAPHAPP_TPRM_")

    data_dir: Path = DATA_DIR / "tprm_data"
    db_dir: Path = DATA_DIR
    db_filename: str = "tprm.db"
    vendors_table: str = "vendors"
    fourth_parties_table: str = "fourth_parties"
    dependencies_table: str = "dependencies"
    transactions_table: str = "transactions"
    events_table: str = "events"
    artifacts_table: str = "artifacts"
    lifecycle_table: str = "lifecycle_transitions"
    edge_data_table: str = "tprm_edge_data"
    node_data_table: str = "tprm_node_data"
    pipeline_runs_table: str = "tprm_pipeline_runs"
    kri_history_table: str = "tprm_kri_history"
    max_rows: int = 10**16

    @property
    def db_url(self) -> Path:
        return self.db_dir / self.db_filename
