from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request

from app.config import settings
from app.model_loader import QwenTriageEngine
from app.schemas import HealthResponse, TicketRequest, TriageResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = QwenTriageEngine(
        model_path=settings.active_model_path,
        model_variant=settings.model_variant,
    )
    yield
    del app.state.engine


app = FastAPI(
    title="Qwen3 Pruned Ticket Triage API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    engine: QwenTriageEngine = request.app.state.engine
    return HealthResponse(status="ok", **engine.metadata())


@app.post("/api/v1/triage", response_model=TriageResponse)
def triage(payload: TicketRequest, request: Request):
    engine: QwenTriageEngine = request.app.state.engine
    try:
        output = engine.predict(payload.ticket_text)
        return TriageResponse(**output)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc