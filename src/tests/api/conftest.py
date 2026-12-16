from typing import Iterator

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_db_paths, get_model_params
from src.api.main import app
from src.config import DBPaths, ModelParams
from src.ingestion import sqlite_store


@pytest.fixture
def db_paths(tmp_path) -> DBPaths:
    return DBPaths(data_dir=tmp_path, db_filename="graph.db", raw_data_table="raw")


@pytest.fixture
def model_params() -> ModelParams:
    return ModelParams(
        source="payer", target="beneficiary", calc_field="amount", sort_by="count",
        nodes_col="account",
    )


@pytest.fixture
def client(db_paths, model_params) -> Iterator[TestClient]:
    app.dependency_overrides[get_db_paths] = lambda: db_paths
    app.dependency_overrides[get_model_params] = lambda: model_params
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def seeded_raw_data(db_paths) -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "payer": ["A", "A", "B", "B", "C"],
            "beneficiary": ["B", "C", "A", "C", "A"],
            "amount": [100.0, 50.0, 10.0, 20.0, 5.0],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    return raw


@pytest.fixture
def seeded_duplicate_names_data(db_paths) -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "payer": ["John Smith", "Smith John", "Unrelated Co"],
            "beneficiary": ["Unrelated Co", "Another Corp", "John Smith"],
            "amount": [100.0, 50.0, 10.0],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    return raw


@pytest.fixture
def seeded_corridor_data(db_paths) -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "payer": ["A", "A", "B"],
            "beneficiary": ["X", "Y", "X"],
            "amount": [100.0, 50.0, 20.0],
            "payer_jurisdiction": ["GB", "GB", "AZ"],
            "beneficiary_jurisdiction": ["GB", "TR", "GB"],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    return raw


@pytest.fixture
def seeded_data_quality_data(db_paths) -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "payer": ["A", "A", "B", None],
            "beneficiary": ["X", "X", "Y", "Z"],
            "amount": [100.0, 100.0, -5.0, 10.0],
            "payer_bank_country": ["GB", "GB", "'33", "US"],
            "beneficiary_bank_country": ["GB", "GB", "US", "UNKNOWN"],
            "payer_type": ["Company", "Company", "Invalid", "Person"],
            "beneficiary_type": ["Company", "Company", "Company", "Company"],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    return raw


@pytest.fixture
def seeded_temporal_data(db_paths) -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "payer": ["A", "B", "C"],
            "beneficiary": ["B", "C", "D"],
            "amount": [100.0, 100.0, 30.0],
            "date": ["2023-01-05", "2023-01-06", "2023-02-15"],
        }
    )
    sqlite_store.write_table(raw, db_paths.db_url, db_paths.raw_data_table)
    return raw
