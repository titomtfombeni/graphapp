from typing import List

import pandas as pd
from pydantic import BaseModel


class TemporalSnapshot(BaseModel):
    window: str
    node_count: int
    edge_count: int
    density: float


class PassThroughRecord(BaseModel):
    window: str
    account: str
    inflow: float
    outflow: float
    pass_through_ratio: float
    is_pass_through: bool


def temporal_snapshots_from_frame(frame: pd.DataFrame) -> List[TemporalSnapshot]:
    return [
        TemporalSnapshot(
            window=str(row["window"]),
            node_count=int(row["node_count"]),
            edge_count=int(row["edge_count"]),
            density=float(row["density"]),
        )
        for row in frame.to_dict(orient="records")
    ]


def pass_through_records_from_frame(frame: pd.DataFrame) -> List[PassThroughRecord]:
    return [
        PassThroughRecord(
            window=str(row["window"]),
            account=str(row["account"]),
            inflow=float(row["inflow"]),
            outflow=float(row["outflow"]),
            pass_through_ratio=float(row["pass_through_ratio"]),
            is_pass_through=bool(row["is_pass_through"]),
        )
        for row in frame.to_dict(orient="records")
    ]
