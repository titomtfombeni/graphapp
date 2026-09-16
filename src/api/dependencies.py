"""Shared FastAPI dependencies - settings are the only shared "state", and
they are immutable, so caching them is not shared mutable state."""

from functools import lru_cache

from src.config import DBPaths, ModelParams


@lru_cache
def get_db_paths() -> DBPaths:
    return DBPaths()


@lru_cache
def get_model_params() -> ModelParams:
    return ModelParams()
