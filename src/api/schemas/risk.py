from typing import List

import pandas as pd
from pydantic import BaseModel


class RiskRecord(BaseModel):
    account: str
    betweenness_score: float
    pagerank_score: float
    amount_dispersion_score: float
    pass_through_score: float
    fan_out_score: float
    lifespan_burst_score: float
    risk_score: float


def risk_records_from_frame(frame: pd.DataFrame) -> List[RiskRecord]:
    return [
        RiskRecord(
            account=str(row["account"]),
            betweenness_score=float(row["betweenness_score"]),
            pagerank_score=float(row["pagerank_score"]),
            amount_dispersion_score=float(row["amount_dispersion_score"]),
            pass_through_score=float(row["pass_through_score"]),
            fan_out_score=float(row["fan_out_score"]),
            lifespan_burst_score=float(row["lifespan_burst_score"]),
            risk_score=float(row["risk_score"]),
        )
        for row in frame.to_dict(orient="records")
    ]
