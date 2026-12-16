"""FastAPI entrypoint - registers routers and error mappings only, no logic
lives here."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.routers import (
    corridors,
    data_quality,
    entities,
    graphs,
    health,
    kri,
    pipeline,
    risk,
    temporal,
    tprm,
)
from src.graphs.loading import GraphNotBuiltError
from src.logging_config import configure_logging

configure_logging()

app = FastAPI(title="Graph Analytics API", version="0.1.0")

app.include_router(health.router)
app.include_router(pipeline.router)
app.include_router(graphs.router)
app.include_router(temporal.router)
app.include_router(risk.router)
app.include_router(entities.router)
app.include_router(corridors.router)
app.include_router(data_quality.router)
app.include_router(kri.router)
app.include_router(tprm.router)


@app.exception_handler(GraphNotBuiltError)
def handle_graph_not_built(request: Request, exc: GraphNotBuiltError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})
