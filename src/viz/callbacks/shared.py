from typing import Tuple

from src.config import DBPaths, ModelParams


def get_settings() -> Tuple[DBPaths, ModelParams]:
    return DBPaths(), ModelParams()
