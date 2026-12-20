"""Single-admin cookie authentication and separate inbound ticket API key."""

import base64
from collections import defaultdict, deque
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
import time

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

COOKIE = "triage_session"
SESSION_SECONDS = 12 * 60 * 60


class LoginRequest(BaseModel):
    password: str = Field(min_length=1)


class AuthManager:
    def __init__(self, password: str, secret_path: Path, *, secure_cookie: bool, inbound_key: str = ""):
        if len(password) < 12:
            raise ValueError("ADMIN_PASSWORD must be at least 12 characters")
        if inbound_key and len(inbound_key) < 24:
            raise ValueError("INBOUND_API_KEY must be at least 24 characters")
        self.password = password
        self.inbound_key = inbound_key
        self.secure_cookie = secure_cookie
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with secret_path.open("xb") as stream:
                stream.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
        self.secret = hmac.digest(secret_path.read_bytes(), password.encode(), "sha256")
        self._attempts = defaultdict(deque)
        self._lock = threading.Lock()

    def check_password(self, password: str, address: str):
        now = time.monotonic()
        with self._lock:
            attempts = self._attempts[address]
            while attempts and now - attempts[0] > 300:
                attempts.popleft()
            if len(attempts) >= 5:
                return "limited"
            if not hmac.compare_digest(self.password, password):
                attempts.append(now)
                return "invalid"
            attempts.clear()
            return "ok"

    def issue(self):
        payload = {"exp": int(time.time()) + SESSION_SECONDS, "csrf": secrets.token_urlsafe(24)}
        body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
        signature = hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()
        return f"{body}.{signature}", payload["csrf"]

    def validate(self, token: str):
        try:
            body, signature = token.split(".", 1)
            expected = hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                return None
            payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            if payload["exp"] <= time.time() or not isinstance(payload["csrf"], str):
                return None
            return payload
        except (ValueError, KeyError, TypeError):
            return None

    def inbound_allowed(self, request: Request):
        if request.method != "POST" or request.url.path != "/api/v1/tickets" or not self.inbound_key:
            return False
        authorization = request.headers.get("authorization", "")
        return authorization.startswith("Bearer ") and hmac.compare_digest(authorization[7:], self.inbound_key)


async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if path == "/" or path.startswith("/static/") or path == "/health/live" or path == "/auth/login":
        return await call_next(request)
    auth = getattr(request.app.state, "auth", None)
    if auth is None:
        return JSONResponse({"detail": "Authentication is not configured"}, status_code=503)
    if auth.inbound_allowed(request):
        return await call_next(request)
    session = auth.validate(request.cookies.get(COOKIE, ""))
    if session is None:
        return JSONResponse({"detail": "Login required"}, status_code=401)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        csrf = request.headers.get("x-csrf-token", "")
        if not csrf or not hmac.compare_digest(csrf, session["csrf"]):
            return JSONResponse({"detail": "Invalid CSRF token"}, status_code=403)
    return await call_next(request)
