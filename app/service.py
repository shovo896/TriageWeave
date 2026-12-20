"""Coordinate cache misses, refreshes and bounded idle-time replay."""

from collections import OrderedDict
import copy
import logging
import threading
import time

from app.cache import ResponseCache, json_payload
from app.schemas import TriageResult
from app.feedback import FeedbackManager

logger = logging.getLogger(__name__)


class TriageService:
    def __init__(self, engine, cache: ResponseCache, *, sleep_enabled=True,
                 idle_seconds=30, interval_seconds=60, start_worker=True):
        if idle_seconds < 0 or interval_seconds <= 0:
            raise ValueError("Invalid sleep learning schedule")
        self.engine, self.cache = engine, cache
        self.sleep_enabled, self.idle_seconds, self.interval_seconds = sleep_enabled, idle_seconds, interval_seconds
        self._work = threading.Lock()
        self._state = threading.RLock()
        self._active = 0
        self._last_activity = time.monotonic()
        self._last_sleep_check = 0.0
        self._pending = OrderedDict()
        self._refreshing = set()
        self._stop = threading.Event()
        self._last_error = None
        self.feedback = FeedbackManager(engine, cache.db_path)
        self.feedback.sync(force=True)
        self._thread = threading.Thread(target=self._worker, name="triage-maintenance", daemon=True)
        if start_worker:
            self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def _lookup(self, ticket, namespace):
        try:
            return self.cache.lookup(ticket, namespace)
        except Exception:
            logger.exception("Cache lookup failed; using model")
            return None

    def _enqueue(self, ticket, namespace):
        key = self.cache.key(ticket, namespace)
        with self._state:
            if key in self._pending or key in self._refreshing:
                return True
            if len(self._pending) >= 32 or self._stop.is_set():
                return False
            self._pending[key] = (ticket, namespace)
            return True

    def _response(self, ticket, namespace, entry, started, hit):
        payload = copy.deepcopy(entry["payload"])
        payload["result"] = TriageResult.model_validate(payload["result"])
        if payload.get("teacher_result"):
            payload["teacher_result"] = TriageResult.model_validate(payload["teacher_result"])
        original_ms = payload["latency_ms"]
        if hit:
            payload = self.engine.relabel_cached(ticket, payload)
            payload["continual_learning"] = {
                **payload.get("continual_learning", {}), "trained": False,
                "skip_reason": "cache_hit", "latency_ms": 0,
            }
            payload["continual_learning"].pop("training_loss", None)
            payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            payload["tokens_generated"] = 0
            payload["tokens_per_sec"] = 0
        stale = entry.get("stale", False)
        payload["cache"] = dict(
            hit=hit, layer=entry.get("source", "miss"), stale=stale,
            age_seconds=round(max(0, self.cache.clock() - entry["generated_at"]), 3),
            original_generation_latency_ms=original_ms,
            refresh_queued=self._enqueue(ticket, namespace) if stale else False,
            key=self.cache.key(ticket, namespace), namespace=namespace,
            generated_at=entry["generated_at"],
        )
        # Internal canonical snapshot for the third layer; never a reused log ID.
        payload["_cache_payload"] = entry["payload"] if payload["json_valid"] and not payload.get("continual_learning", {}).get("error") else None
        return self.feedback.apply(ticket, payload)

    def submit_feedback(self, log_id, feedback):
        with self._state:
            self._active += 1
        try:
            with self._work:
                return self.feedback.submit(log_id, feedback)
        finally:
            with self._state:
                self._active -= 1
                self._last_activity = time.monotonic()

    def predict(self, ticket):
        started = time.perf_counter()
        with self._state:
            self._active += 1
            self._last_activity = time.monotonic()
        try:
            namespace = self.engine.cache_namespace()
            entry = self._lookup(ticket, namespace)
            if entry:
                return self._response(ticket, namespace, entry, started, True)
            # Recheck after acquiring the model lane: concurrent identical misses generate once.
            with self._work:
                namespace = self.engine.cache_namespace()
                entry = self._lookup(ticket, namespace)
                if entry:
                    return self._response(ticket, namespace, entry, started, True)
                output = self.engine.predict(ticket)
                namespace = self.engine.cache_namespace()
                entry = {"payload": json_payload(output), "generated_at": self.cache.clock()}
                if output["json_valid"] and not output.get("continual_learning", {}).get("error"):
                    try:
                        entry = self.cache.put(ticket, namespace, output)
                    except Exception:
                        logger.exception("Cache write failed; returning generated response")
                return self._response(ticket, namespace, entry, started, False)
        finally:
            with self._state:
                self._active -= 1
                self._last_activity = time.monotonic()

    def maintenance_once(self):
        """A short sleep cycle, or one refresh. Foreground work takes priority."""
        with self._state:
            if self._active or self._stop.is_set():
                return
        if not self._work.acquire(blocking=False):
            return
        refresh_key = None
        try:
            self.feedback.sync()
            with self._state:
                if self._active:
                    return
                now = time.monotonic()
                idle = now - self._last_activity >= self.idle_seconds
                if self._pending:
                    refresh_key, (ticket, namespace) = self._pending.popitem(last=False)
                    self._refreshing.add(refresh_key)
                elif self.sleep_enabled and idle and now - self._last_sleep_check >= self.interval_seconds:
                    self._last_sleep_check = now
                else:
                    return
            if refresh_key:
                if namespace == self.engine.cache_namespace():
                    output = self.engine.predict(ticket, learn=False)
                    if output["json_valid"]:
                        self.cache.put(ticket, namespace, output)
            else:
                self.engine.sleep_learn()
            with self._state:
                self._last_error = None
        except Exception:
            logger.exception("Background maintenance failed")
            with self._state:
                self._last_error = "maintenance_failed"
        finally:
            if refresh_key:
                with self._state:
                    self._refreshing.discard(refresh_key)
            self._work.release()

    def _worker(self):
        while not self._stop.wait(1):
            self.maintenance_once()

    def status(self):
        with self._state:
            return dict(worker_running=self._thread.is_alive(), sleep_enabled=self.sleep_enabled,
                        idle_seconds=self.idle_seconds, interval_seconds=self.interval_seconds,
                        active_requests=self._active, pending_refreshes=len(self._pending),
                        refreshing=len(self._refreshing), last_error=self._last_error,
                        feedback_error=self.feedback.last_error)
