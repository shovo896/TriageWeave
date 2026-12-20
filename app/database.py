import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dataset_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_text TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL CHECK(category IN ('billing', 'shipping', 'technical', 'refund', 'general')),
    sentiment TEXT NOT NULL CHECK(sentiment IN ('positive', 'neutral', 'negative')),
    urgency TEXT NOT NULL CHECK(urgency IN ('high', 'medium', 'low')),
    split TEXT NOT NULL CHECK(split IN ('calibration', 'eval')),
    language TEXT NOT NULL DEFAULT 'en',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS triage_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_text TEXT NOT NULL,
    category TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    urgency TEXT NOT NULL,
    summary TEXT NOT NULL,
    raw_output TEXT,
    json_valid INTEGER NOT NULL CHECK(json_valid IN (0, 1)),
    latency_ms REAL NOT NULL,
    tokens_generated INTEGER NOT NULL,
    tokens_per_sec REAL NOT NULL,
    model_variant TEXT NOT NULL,
    model_path TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS pruning_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    method TEXT NOT NULL,
    base_model_id TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    calibration_count INTEGER NOT NULL,
    prune_ratio REAL NOT NULL,
    old_intermediate_size INTEGER NOT NULL,
    new_intermediate_size INTEGER NOT NULL,
    params_before_m REAL NOT NULL,
    params_after_m REAL NOT NULL,
    params_removed_m REAL NOT NULL,
    total_reduction_pct REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS triage_learning (
    log_id INTEGER PRIMARY KEY REFERENCES triage_logs(id) ON DELETE CASCADE,
    teacher_result TEXT NOT NULL,
    learning_details TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_variant TEXT NOT NULL,
    model_path TEXT NOT NULL,
    eval_count INTEGER NOT NULL,
    total_params_m REAL NOT NULL,
    intermediate_size INTEGER NOT NULL,
    disk_mb REAL,
    avg_latency_ms REAL NOT NULL,
    avg_tokens_per_sec REAL NOT NULL,
    json_valid_pct REAL NOT NULL,
    category_acc_pct REAL NOT NULL,
    urgency_acc_pct REAL NOT NULL,
    sentiment_acc_pct REAL NOT NULL,
    pruning_run_id INTEGER REFERENCES pruning_runs(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_dataset_split ON dataset_samples(split);
CREATE INDEX IF NOT EXISTS idx_triage_variant_time ON triage_logs(model_variant, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_benchmark_time ON benchmark_runs(created_at DESC);

CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    payload TEXT NOT NULL,
    generated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS triage_cache_audit (
    log_id INTEGER PRIMARY KEY REFERENCES triage_logs(id) ON DELETE CASCADE,
    cache_key TEXT NOT NULL,
    namespace TEXT NOT NULL,
    payload TEXT NOT NULL,
    generated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_history ON triage_cache_audit(namespace, cache_key, generated_at DESC);

CREATE TABLE IF NOT EXISTS feedback_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    log_id INTEGER REFERENCES triage_logs(id) ON DELETE SET NULL,
    ticket_text TEXT NOT NULL,
    labels TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS verified_labels (
    ticket_text TEXT PRIMARY KEY,
    labels TEXT NOT NULL,
    feedback_id INTEGER NOT NULL REFERENCES feedback_events(id)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_message TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'api',
    latest_log_id INTEGER REFERENCES triage_logs(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_support_tickets_recent ON support_tickets(id DESC);
"""


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = db_path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        # Show previously processed customer messages in the new inbox once.
        conn.execute("""
            INSERT INTO support_tickets (customer_message, source, latest_log_id)
            SELECT l.ticket_text, 'legacy', MAX(l.id)
            FROM triage_logs l
            WHERE NOT EXISTS (
                SELECT 1 FROM support_tickets t
                WHERE t.customer_message = l.ticket_text
            )
            GROUP BY l.ticket_text
        """)
