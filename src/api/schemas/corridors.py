from typing import List

import pandas as pd
from pydantic import BaseModel


class CorridorRecord(BaseModel):
    source_region: str
    target_region: str
    count: int
    total: float


def corridor_records_from_frame(frame: pd.DataFrame) -> List[CorridorRecord]:
    return [
        CorridorRecord(
            source_region=str(row["source_region"]),
            target_region=str(row["target_region"]),
            count=int(row["count"]),
            total=float(row["total"]),
        )
        for row in frame.to_dict(orient="records")
    ]
