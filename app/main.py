from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request

from app.config import settings
from app.database import get_connection, init_db
from app.repository import count_dataset_samples, count_triage_logs, save_triage_log
from app.model_loader import QwenTriageEngine
from app.schemas import HealthResponse, TicketRequest, TriageResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.engine = QwenTriageEngine(
        model_path=settings.active_model_path,
        model_variant=settings.model_variant,
        continual_enabled=settings.continual_enabled,
    )
    try:
        yield
    finally:
        app.state.engine.close()
        del app.state.engine


app = FastAPI(
    title="Qwen3 Pruned Ticket Triage API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    engine: QwenTriageEngine = request.app.state.engine
    with get_connection() as conn:
        return HealthResponse(
            status="ok", **engine.metadata(), db_path=str(settings.db_path),
            total_logs=count_triage_logs(conn), dataset_counts=count_dataset_samples(conn),
        )


@app.post("/api/v1/triage", response_model=TriageResponse)
def triage(payload: TicketRequest, request: Request):
    engine: QwenTriageEngine = request.app.state.engine
    try:
        output = engine.predict(payload.ticket_text)
        with get_connection() as conn:
            log_id = save_triage_log(conn, payload.ticket_text, output, engine.model_path)
        return TriageResponse(log_id=log_id, **output)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.get("/api/v1/learning")
def learning_status(request: Request):
    return request.app.state.engine.learning_status()
