from pydantic import BaseModel


class PipelineRunResult(BaseModel):
    raw_rows: int
    edge_rows: int
    node_rows: int
