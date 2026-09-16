from typing import List, Optional

import pandas as pd
from pydantic import BaseModel


class PipelineRunResult(BaseModel):
    run_id: Optional[str]
    raw_rows: int
    edge_rows: int
    node_rows: int


class PipelineRunRecord(BaseModel):
    run_id: str
    ran_at: str
    raw_rows: int
    edge_rows: int
    node_rows: int
    edge_table: str
    node_table: str


def pipeline_run_records_from_frame(frame: pd.DataFrame) -> List[PipelineRunRecord]:
    return [
        PipelineRunRecord(
            run_id=str(row["run_id"]),
            ran_at=str(row["ran_at"]),
            raw_rows=int(row["raw_rows"]),
            edge_rows=int(row["edge_rows"]),
            node_rows=int(row["node_rows"]),
            edge_table=str(row["edge_table"]),
            node_table=str(row["node_table"]),
        )
        for row in frame.to_dict(orient="records")
    ]
