"""Read and write graph/transaction tables from the SQLite store.

This is the only module allowed to touch the database file directly -
everything else in ``src`` works on in-memory DataFrames.
"""

import logging
import re
import sqlite3
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_CONNECT_TIMEOUT_SECONDS = 42


def _validate_table_name(table_name: str) -> str:
    """Guard against SQL injection via interpolated table names."""
    if not _IDENTIFIER_RE.match(table_name):
        raise ValueError(f"Invalid table name: {table_name!r}")
    return table_name


def read_table(db_path: Path, table_name: str, max_rows: int = 10**16) -> pd.DataFrame:
    """Read an entire table (up to ``max_rows``) into a DataFrame."""
    table_name = _validate_table_name(table_name)
    with sqlite3.connect(db_path, timeout=_CONNECT_TIMEOUT_SECONDS) as conn:
        query = f"SELECT * FROM {table_name} LIMIT {int(max_rows)}"
        return pd.read_sql_query(query, conn)


def create_table_if_missing(db_path: Path, table_name: str) -> None:
    """Create the edge/node stats table schema if it does not already exist."""
    table_name = _validate_table_name(table_name)
    with sqlite3.connect(db_path, timeout=_CONNECT_TIMEOUT_SECONDS) as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                ID INTEGER,
                payer_name_norm TEXT,
                beneficiary_name_norm TEXT,
                amount_usd TEXT,
                count INTEGER,
                sum REAL,
                mean REAL,
                median REAL,
                max REAL,
                std REAL,
                cov REAL,
                amtbins TEXT,
                cntbins TEXT
            )
            """
        )
        conn.commit()


def write_table(dataframe: pd.DataFrame, db_path: Path, table_name: str) -> None:
    """Overwrite ``table_name`` with the contents of ``dataframe``."""
    table_name = _validate_table_name(table_name)
    with sqlite3.connect(db_path, timeout=_CONNECT_TIMEOUT_SECONDS) as conn:
        dataframe.to_sql(table_name, conn, if_exists="replace", index=False)
    logger.info("Wrote %d rows to table %s", len(dataframe), table_name)


def append_table(dataframe: pd.DataFrame, db_path: Path, table_name: str) -> None:
    """Append rows to ``table_name``, creating it if it doesn't exist yet.

    Unlike ``write_table``, this never discards existing rows - for audit
    logs (e.g. pipeline run history) where overwriting would lose history.
    """
    table_name = _validate_table_name(table_name)
    with sqlite3.connect(db_path, timeout=_CONNECT_TIMEOUT_SECONDS) as conn:
        dataframe.to_sql(table_name, conn, if_exists="append", index=False)
    logger.info("Appended %d rows to table %s", len(dataframe), table_name)
