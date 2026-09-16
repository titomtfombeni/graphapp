from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/health", tags=["health"])


class HealthStatus(BaseModel):
    status: str


@router.get("", response_model=HealthStatus)
def health_check() -> HealthStatus:
    return HealthStatus(status="ok")
