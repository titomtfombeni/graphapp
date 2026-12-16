import pandas as pd
import pytest

from src.ingestion import sqlite_store


def test_write_then_read_round_trip(tmp_path):
    db_path = tmp_path / "test.db"
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    sqlite_store.write_table(df, db_path, "mytable")
    result = sqlite_store.read_table(db_path, "mytable")

    pd.testing.assert_frame_equal(result, df)


def test_read_table_respects_max_rows(tmp_path):
    db_path = tmp_path / "test.db"
    df = pd.DataFrame({"a": range(10)})
    sqlite_store.write_table(df, db_path, "mytable")

    result = sqlite_store.read_table(db_path, "mytable", max_rows=3)
    assert len(result) == 3


def test_create_table_if_missing_is_idempotent(tmp_path):
    db_path = tmp_path / "test.db"
    sqlite_store.create_table_if_missing(db_path, "mytable")
    sqlite_store.create_table_if_missing(db_path, "mytable")  # should not raise

    result = sqlite_store.read_table(db_path, "mytable")
    assert list(result.columns[:2]) == ["ID", "payer_name_norm"]


def test_rejects_unsafe_table_names(tmp_path):
    db_path = tmp_path / "test.db"
    with pytest.raises(ValueError):
        sqlite_store.read_table(db_path, "mytable; DROP TABLE mytable;--")


def test_append_table_creates_table_on_first_call(tmp_path):
    db_path = tmp_path / "test.db"
    df = pd.DataFrame({"a": [1], "b": ["x"]})
    sqlite_store.append_table(df, db_path, "mytable")

    result = sqlite_store.read_table(db_path, "mytable")
    pd.testing.assert_frame_equal(result, df)


def test_append_table_adds_to_existing_rows_rather_than_replacing(tmp_path):
    db_path = tmp_path / "test.db"
    sqlite_store.append_table(pd.DataFrame({"a": [1]}), db_path, "mytable")
    sqlite_store.append_table(pd.DataFrame({"a": [2]}), db_path, "mytable")

    result = sqlite_store.read_table(db_path, "mytable")
    assert list(result["a"]) == [1, 2]


def test_append_table_rejects_unsafe_table_names(tmp_path):
    db_path = tmp_path / "test.db"
    with pytest.raises(ValueError):
        sqlite_store.append_table(pd.DataFrame({"a": [1]}), db_path, "bad; DROP TABLE x;--")
