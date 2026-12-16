"""Ingestion and SQLite persistence for Third-Party Risk Management (TPRM) tables."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import TPRMConfig
from src.ingestion import sqlite_store


@dataclass
class TPRMDataset:
    """Core raw operational tables for TPRM analytics."""

    vendors: pd.DataFrame
    fourth_parties: pd.DataFrame
    dependencies: pd.DataFrame
    transactions: pd.DataFrame
    events: pd.DataFrame
    artifacts: pd.DataFrame
    lifecycle_transitions: pd.DataFrame


def load_tprm_csvs(data_dir: Path) -> TPRMDataset:
    """Read the core raw TPRM CSV files from ``data_dir``."""
    return TPRMDataset(
        vendors=pd.read_csv(data_dir / "vendors.csv"),
        fourth_parties=pd.read_csv(data_dir / "fourth_parties.csv"),
        dependencies=pd.read_csv(data_dir / "dependencies.csv"),
        transactions=pd.read_csv(data_dir / "transactions.csv"),
        events=pd.read_csv(data_dir / "events.csv"),
        artifacts=pd.read_csv(data_dir / "artifacts.csv"),
        lifecycle_transitions=pd.read_csv(data_dir / "lifecycle_transitions.csv"),
    )


def write_tprm_dataset(dataset: TPRMDataset, config: TPRMConfig) -> None:
    """Persist all raw TPRM tables into the configured SQLite database."""
    db_url = config.db_url
    sqlite_store.write_table(dataset.vendors, db_url, config.vendors_table)
    sqlite_store.write_table(dataset.fourth_parties, db_url, config.fourth_parties_table)
    sqlite_store.write_table(dataset.dependencies, db_url, config.dependencies_table)
    sqlite_store.write_table(dataset.transactions, db_url, config.transactions_table)
    sqlite_store.write_table(dataset.events, db_url, config.events_table)
    sqlite_store.write_table(dataset.artifacts, db_url, config.artifacts_table)
    sqlite_store.write_table(dataset.lifecycle_transitions, db_url, config.lifecycle_table)


def read_tprm_dataset(config: TPRMConfig) -> TPRMDataset:
    """Load all raw TPRM tables back from the configured SQLite database."""
    db_url = config.db_url
    limit = config.max_rows
    return TPRMDataset(
        vendors=sqlite_store.read_table(db_url, config.vendors_table, limit),
        fourth_parties=sqlite_store.read_table(db_url, config.fourth_parties_table, limit),
        dependencies=sqlite_store.read_table(db_url, config.dependencies_table, limit),
        transactions=sqlite_store.read_table(db_url, config.transactions_table, limit),
        events=sqlite_store.read_table(db_url, config.events_table, limit),
        artifacts=sqlite_store.read_table(db_url, config.artifacts_table, limit),
        lifecycle_transitions=sqlite_store.read_table(db_url, config.lifecycle_table, limit),
    )
