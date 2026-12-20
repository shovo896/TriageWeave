from contextlib import asynccontextmanager
import time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import get_connection, init_db
from app.repository import (count_dataset_samples, count_triage_logs, save_triage_log,
                            create_support_ticket, list_support_tickets, get_support_ticket, set_ticket_result)
from app.model_loader import QwenTriageEngine
from app.schemas import FeedbackRequest, HealthResponse, TicketRequest, TriageResponse, IncomingTicket, InboxTicket
from app.cache import ResponseCache
from app.service import TriageService
from app.auth import AuthManager, LoginRequest, COOKIE, auth_middleware
import os

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.auth = AuthManager(
        os.getenv("ADMIN_PASSWORD", ""), settings.db_path.parent / "auth-secret",
        secure_cookie=os.getenv("AUTH_COOKIE_SECURE", "false").lower() == "true",
        inbound_key=os.getenv("INBOUND_API_KEY", ""),
    )
    init_db()
    app.state.engine = QwenTriageEngine(
        model_path=settings.active_model_path,
        model_variant=settings.model_variant,
        continual_enabled=settings.continual_enabled,
    )
    service = None
    try:
        service = TriageService(
            app.state.engine,
            ResponseCache(settings.db_path, ttl=settings.cache_ttl_seconds, stale_ttl=settings.cache_stale_seconds),
            sleep_enabled=settings.sleep_enabled, idle_seconds=settings.sleep_idle_seconds,
            interval_seconds=settings.sleep_interval_seconds,
        )
        app.state.service = service
        yield
    finally:
        if service is not None:
            service.close()
        app.state.engine.close()
        del app.state.engine


app = FastAPI(
    title="Qwen3 Pruned Ticket Triage API",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.middleware("http")(auth_middleware)


@app.get("/health/live", include_in_schema=False)
def live_health():
    return {"status": "ok"}


@app.post("/auth/login", include_in_schema=False)
def login(payload: LoginRequest, request: Request):
    auth = request.app.state.auth
    result = auth.check_password(payload.password, request.client.host if request.client else "unknown")
    if result == "limited":
        raise HTTPException(status_code=429, detail="Too many login attempts. Try again later.")
    if result != "ok":
        raise HTTPException(status_code=401, detail="Incorrect password")
    token, csrf = auth.issue()
    response = JSONResponse({"authenticated": True, "csrf_token": csrf})
    response.set_cookie(COOKIE, token, max_age=12 * 60 * 60, httponly=True,
                        secure=auth.secure_cookie, samesite="strict", path="/")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/auth/me", include_in_schema=False)
def current_session(request: Request):
    session = request.app.state.auth.validate(request.cookies.get(COOKIE, ""))
    return {"authenticated": True, "csrf_token": session["csrf"]}


@app.post("/auth/logout", include_in_schema=False)
def logout():
    response = JSONResponse({"authenticated": False})
    response.delete_cookie(COOKIE, path="/")
    return response


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(WEB_DIR / "index.html")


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
        started = time.perf_counter()
        output = request.app.state.service.predict(payload.ticket_text)
        with get_connection() as conn:
            log_id = save_triage_log(conn, payload.ticket_text, output, engine.model_path)
        return TriageResponse(log_id=log_id, response_time_ms=round((time.perf_counter() - started) * 1000, 2), **output)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/api/v1/tickets", response_model=InboxTicket, status_code=201)
def receive_ticket(payload: IncomingTicket):
    """Customer channel or integration posts the incoming message here."""
    with get_connection() as conn:
        ticket_id = create_support_ticket(conn, payload.customer_message)
        return InboxTicket(**get_support_ticket(conn, ticket_id))


@app.get("/api/v1/tickets", response_model=list[InboxTicket])
def inbox(limit: int = 50):
    with get_connection() as conn:
        return [InboxTicket(**row) for row in list_support_tickets(conn, max(1, min(limit, 100)))]


@app.get("/api/v1/tickets/{ticket_id}", response_model=InboxTicket)
def ticket_detail(ticket_id: int):
    with get_connection() as conn:
        ticket = get_support_ticket(conn, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return InboxTicket(**ticket)


@app.post("/api/v1/tickets/{ticket_id}/triage", response_model=TriageResponse)
def triage_inbox_ticket(ticket_id: int, request: Request):
    with get_connection() as conn:
        ticket = get_support_ticket(conn, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    result = triage(TicketRequest(ticket_text=ticket["customer_message"]), request)
    with get_connection() as conn:
        set_ticket_result(conn, ticket_id, result.log_id)
    return result


@app.get("/api/v1/learning")
def learning_status(request: Request):
    return {**request.app.state.engine.learning_status(), "background": request.app.state.service.status()}


@app.get("/api/v1/cache")
def cache_status(request: Request):
    return {**request.app.state.service.cache.status(), "background": request.app.state.service.status()}


@app.put("/api/v1/triage/{log_id}/feedback")
def submit_feedback(log_id: int, payload: FeedbackRequest, request: Request):
    try:
        return request.app.state.service.submit_feedback(log_id, payload)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/triage/{log_id}/feedback")
def get_feedback(log_id: int, request: Request):
    try:
        result = request.app.state.service.feedback.get(log_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="No feedback submitted for this ticket")
    return result
