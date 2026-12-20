"""Durable human corrections and restart-safe supervised training delivery."""

import json
import logging
import time

from app.database import get_connection
from app.repository import get_triage_log

logger = logging.getLogger(__name__)
FIELDS = ("category", "sentiment", "urgency")


class FeedbackManager:
    def __init__(self, engine, db_path):
        self.engine, self.db_path = engine, db_path
        self.last_error = None
        self._last_sync = 0.
        engine.verified_lookup = self.labels

    def labels(self, ticket):
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT labels FROM verified_labels WHERE ticket_text = :ticket",
                               {"ticket": ticket.strip()}).fetchone()
        return json.loads(row["labels"]) if row else {}

    def _format(self, row):
        learner = getattr(self.engine, "learner", None)
        applied = learner is not None and learner.status()["last_feedback_id"] >= row["id"]
        return dict(feedback_id=row["id"], log_id=row["log_id"], verified_labels=json.loads(row["labels"]),
                    created_at=row["created_at"], applied_to_network=applied,
                    training_status="applied" if applied else "pending" if learner else "disabled",
                    correction_active=True)

    def get(self, log_id):
        with get_connection(self.db_path) as conn:
            log = get_triage_log(conn, log_id)
            if log is None:
                raise LookupError("Ticket log not found")
            row = conn.execute(
                "SELECT e.* FROM verified_labels v JOIN feedback_events e ON e.id=v.feedback_id "
                "WHERE v.ticket_text = :ticket", {"ticket": log["ticket_text"].strip()},
            ).fetchone()
        return self._format(row) if row else None

    def submit(self, log_id, feedback):
        # Caller serializes this with model generation, replay and other submissions.
        with get_connection(self.db_path) as conn:
            log = get_triage_log(conn, log_id)
            if log is None:
                raise LookupError("Ticket log not found")
            ticket = log["ticket_text"].strip()
            current = conn.execute("SELECT * FROM verified_labels WHERE ticket_text = :ticket", {"ticket": ticket}).fetchone()
            merged = json.loads(current["labels"]) if current else {}
            changes = ({name: merged.get(name, log[name]) for name in FIELDS}
                       if feedback.is_correct else feedback.model_dump(exclude_none=True, exclude={"is_correct"}))
            labels = {**merged, **changes}
            if current is None or labels != merged:
                cursor = conn.execute(
                    "INSERT INTO feedback_events (log_id, ticket_text, labels) VALUES (:log, :ticket, :labels)",
                    {"log": log_id, "ticket": ticket, "labels": json.dumps(labels)},
                )
                conn.execute(
                    "INSERT INTO verified_labels VALUES (:ticket, :labels, :id) "
                    "ON CONFLICT(ticket_text) DO UPDATE SET labels=excluded.labels, feedback_id=excluded.feedback_id",
                    {"ticket": ticket, "labels": json.dumps(labels), "id": cursor.lastrowid},
                )
        # Commit the correction first. A training failure never loses a reviewer's label.
        self.sync(force=True)
        return self.get(log_id)

    def sync(self, force=False):
        learner = getattr(self.engine, "learner", None)
        if learner is None or (not force and time.monotonic() - self._last_sync < 5):
            return
        self._last_sync = time.monotonic()
        try:
            last_id = learner.status()["last_feedback_id"]
            with get_connection(self.db_path) as conn:
                rows = conn.execute("SELECT * FROM feedback_events WHERE id > :id ORDER BY id LIMIT 16", {"id": last_id}).fetchall()
            for row in rows:
                self.engine.learn_feedback(row["ticket_text"], json.loads(row["labels"]), row["id"])
            self.last_error = None
        except Exception:
            logger.exception("Feedback training deferred; correction remains active")
            self.last_error = "feedback_training_pending"

    def apply(self, ticket, output):
        labels = self.labels(ticket)
        if labels:
            output["result"] = output["result"].model_copy(update=labels)
            learning = output["continual_learning"]
            learning["base_prediction_source"] = learning.get("prediction_source")
            learning["prediction_source"] = "human_feedback"
            learning["verified_fields"] = sorted(labels)
        return output
