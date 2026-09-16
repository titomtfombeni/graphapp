from typing import List

import pandas as pd
from pydantic import BaseModel


class DuplicateCandidate(BaseModel):
    name: str
    cluster_id: int
    cluster_size: int
    canonical_name: str
    transaction_count: int


def duplicate_candidates_from_frame(frame: pd.DataFrame) -> List[DuplicateCandidate]:
    return [
        DuplicateCandidate(
            name=str(row["name"]),
            cluster_id=int(row["cluster_id"]),
            cluster_size=int(row["cluster_size"]),
            canonical_name=str(row["canonical_name"]),
            transaction_count=int(row["transaction_count"]),
        )
        for row in frame.to_dict(orient="records")
    ]
