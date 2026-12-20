import sqlite3
import json
from typing import Any


# ---------- Dataset Samples ----------

def insert_dataset_sample(conn: sqlite3.Connection, sample: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO dataset_samples (ticket_text, category, sentiment, urgency, split, language)
        VALUES (:ticket_text, :category, :sentiment, :urgency, :split, :language)
        """,
        {
            "ticket_text": sample["ticket_text"].strip(),
            "category": sample["category"],
            "sentiment": sample["sentiment"],
            "urgency": sample["urgency"],
            "split": sample["split"],
            "language": sample.get("language", "en"),
        },
    )
    return int(cur.lastrowid)


def bulk_insert_dataset_samples(conn: sqlite3.Connection, samples: list[dict[str, Any]]) -> int:
    before = conn.execute("SELECT COUNT(*) FROM dataset_samples").fetchone()[0]
    conn.executemany(
        """
        INSERT OR IGNORE INTO dataset_samples
            (ticket_text, category, sentiment, urgency, split, language)
        VALUES (:ticket_text, :category, :sentiment, :urgency, :split, :language)
        """,
        [
            {
                "ticket_text": s["ticket_text"].strip(),
                "category": s["category"],
                "sentiment": s["sentiment"],
                "urgency": s["urgency"],
                "split": s["split"],
                "language": s.get("language", "en"),
            }
            for s in samples
        ],
    )
    after = conn.execute("SELECT COUNT(*) FROM dataset_samples").fetchone()[0]
    return int(after - before)


def get_dataset_samples(conn: sqlite3.Connection, split: str | None = None) -> list[dict[str, Any]]:
    if split:
        rows = conn.execute(
            "SELECT * FROM dataset_samples WHERE split = :split ORDER BY id ASC",
            {"split": split},
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM dataset_samples ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def count_dataset_samples(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT split, COUNT(*) AS cnt FROM dataset_samples GROUP BY split"
    ).fetchall()
    counts = {r["split"]: int(r["cnt"]) for r in rows}
    counts.setdefault("calibration", 0)
    counts.setdefault("eval", 0)
    return counts


# ---------- Triage Logs ----------

def create_support_ticket(conn: sqlite3.Connection, message: str) -> int:
    cur = conn.execute(
        "INSERT INTO support_tickets (customer_message) VALUES (:message)",
        {"message": message.strip()},
    )
    return int(cur.lastrowid)


def list_support_tickets(conn: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    rows = conn.execute("""
        SELECT t.id, t.customer_message, t.source, t.created_at, t.latest_log_id,
               l.category, l.sentiment, l.urgency, l.summary, v.labels AS verified_labels
        FROM support_tickets t
        LEFT JOIN triage_logs l ON l.id = t.latest_log_id
        LEFT JOIN verified_labels v ON v.ticket_text = t.customer_message
        ORDER BY t.id DESC LIMIT :limit
    """, {"limit": limit}).fetchall()
    return [{**dict(row), "verified_labels": json.loads(row["verified_labels"] or "{}")}
            for row in rows]


def get_support_ticket(conn: sqlite3.Connection, ticket_id: int) -> dict[str, Any] | None:
    row = conn.execute("""
        SELECT t.id, t.customer_message, t.source, t.created_at, t.latest_log_id,
               l.category, l.sentiment, l.urgency, l.summary, v.labels AS verified_labels
        FROM support_tickets t
        LEFT JOIN triage_logs l ON l.id = t.latest_log_id
        LEFT JOIN verified_labels v ON v.ticket_text = t.customer_message
        WHERE t.id = :id
    """, {"id": ticket_id}).fetchone()
    return {**dict(row), "verified_labels": json.loads(row["verified_labels"] or "{}") } if row else None


def set_ticket_result(conn: sqlite3.Connection, ticket_id: int, log_id: int) -> None:
    conn.execute("UPDATE support_tickets SET latest_log_id = :log WHERE id = :id",
                 {"log": log_id, "id": ticket_id})

def save_triage_log(
    conn: sqlite3.Connection, ticket_text: str, prediction: dict[str, Any], model_path: str
) -> int:
    res = prediction["result"]
    cur = conn.execute(
        """
        INSERT INTO triage_logs (
            ticket_text, category, sentiment, urgency, summary, raw_output,
            json_valid, latency_ms, tokens_generated, tokens_per_sec,
            model_variant, model_path
        )
        VALUES (:ticket_text, :category, :sentiment, :urgency, :summary, :raw_output, :json_valid, :latency_ms, :tokens_generated, :tokens_per_sec, :model_variant, :model_path)
        """,
        {
            "ticket_text": ticket_text,
            "category": res.category,
            "sentiment": res.sentiment,
            "urgency": res.urgency,
            "summary": res.summary,
            "raw_output": prediction.get("raw_output"),
            "json_valid": int(prediction["json_valid"]),
            "latency_ms": prediction["latency_ms"],
            "tokens_generated": prediction["tokens_generated"],
            "tokens_per_sec": prediction["tokens_per_sec"],
            "model_variant": prediction["model_variant"],
            "model_path": model_path,
        },
    )
    log_id = int(cur.lastrowid)
    if "continual_learning" in prediction:
        teacher = prediction.get("teacher_result", res)
        conn.execute(
            "INSERT INTO triage_learning (log_id, teacher_result, learning_details) "
            "VALUES (:log_id, :teacher_result, :learning_details)",
            {"log_id": log_id, "teacher_result": teacher.model_dump_json(),
             "learning_details": json.dumps(prediction["continual_learning"])},
        )
    if prediction.get("_cache_payload") is not None:
        cache = prediction["cache"]
        conn.execute(
            "INSERT INTO triage_cache_audit (log_id, cache_key, namespace, payload, generated_at) "
            "VALUES (:log_id, :key, :namespace, :payload, :generated_at)",
            {"log_id": log_id, "key": cache["key"], "namespace": cache["namespace"],
             "payload": json.dumps(prediction["_cache_payload"]), "generated_at": cache["generated_at"]},
        )
    return log_id


def _format_log_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["json_valid"] = bool(data["json_valid"])
    return data


def list_triage_logs(
    conn: sqlite3.Connection, limit: int = 20, model_variant: str | None = None
) -> list[dict[str, Any]]:
    if model_variant:
        rows = conn.execute(
            "SELECT * FROM triage_logs WHERE model_variant = :model_variant ORDER BY id DESC LIMIT :limit",
            {"model_variant": model_variant, "limit": limit},
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM triage_logs ORDER BY id DESC LIMIT :limit",
            {"limit": limit},
        ).fetchall()
    return [_format_log_row(r) for r in rows]


def get_triage_log(conn: sqlite3.Connection, log_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM triage_logs WHERE id = :id", {"id": log_id}).fetchone()
    return _format_log_row(row) if row else None


def delete_triage_log(conn: sqlite3.Connection, log_id: int) -> bool:
    cur = conn.execute("DELETE FROM triage_logs WHERE id = :id", {"id": log_id})
    return cur.rowcount > 0


def count_triage_logs(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM triage_logs").fetchone()[0])


def get_variant_stats(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT
            model_variant,
            COUNT(*) AS total_requests,
            ROUND(AVG(latency_ms), 2) AS avg_latency_ms,
            ROUND(AVG(tokens_per_sec), 2) AS avg_tokens_per_sec,
            ROUND(AVG(json_valid) * 100.0, 1) AS json_valid_pct
        FROM triage_logs
        GROUP BY model_variant
        ORDER BY model_variant ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


# ---------- Pruning & Benchmark Runs ----------

def save_pruning_run(conn: sqlite3.Connection, run: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO pruning_runs (
            method, base_model_id, output_dir, calibration_count, prune_ratio,
            old_intermediate_size, new_intermediate_size,
            params_before_m, params_after_m, params_removed_m, total_reduction_pct
        )
        VALUES (:method, :base_model_id, :output_dir, :calibration_count, :prune_ratio, :old_intermediate_size, :new_intermediate_size, :params_before_m, :params_after_m, :params_removed_m, :total_reduction_pct)
        """,
        {
            "method": run["method"],
            "base_model_id": run["base_model_id"],
            "output_dir": run["output_dir"],
            "calibration_count": run["calibration_count"],
            "prune_ratio": run["prune_ratio"],
            "old_intermediate_size": run["old_intermediate_size"],
            "new_intermediate_size": run["new_intermediate_size"],
            "params_before_m": run["params_before_m"],
            "params_after_m": run["params_after_m"],
            "params_removed_m": run["params_removed_m"],
            "total_reduction_pct": run["total_reduction_pct"],
        },
    )
    return int(cur.lastrowid)


def get_latest_pruning_run(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM pruning_runs ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def list_pruning_runs(conn: sqlite3.Connection, limit: int = 10) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM pruning_runs ORDER BY id DESC LIMIT :limit", {"limit": limit}).fetchall()
    return [dict(r) for r in rows]


def save_benchmark_run(conn: sqlite3.Connection, run: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO benchmark_runs (
            model_variant, model_path, eval_count, total_params_m, intermediate_size,
            disk_mb, avg_latency_ms, avg_tokens_per_sec,
            json_valid_pct, category_acc_pct, urgency_acc_pct, sentiment_acc_pct,
            pruning_run_id
        )
        VALUES (:model_variant, :model_path, :eval_count, :total_params_m, :intermediate_size, :disk_mb, :avg_latency_ms, :avg_tokens_per_sec, :json_valid_pct, :category_acc_pct, :urgency_acc_pct, :sentiment_acc_pct, :pruning_run_id)
        """,
        {
            "model_variant": run["model_variant"],
            "model_path": run["model_path"],
            "eval_count": run["eval_count"],
            "total_params_m": run["total_params_m"],
            "intermediate_size": run["intermediate_size"],
            "disk_mb": run.get("disk_mb"),
            "avg_latency_ms": run["avg_latency_ms"],
            "avg_tokens_per_sec": run["avg_tokens_per_sec"],
            "json_valid_pct": run["json_valid_pct"],
            "category_acc_pct": run["category_acc_pct"],
            "urgency_acc_pct": run["urgency_acc_pct"],
            "sentiment_acc_pct": run["sentiment_acc_pct"],
            "pruning_run_id": run.get("pruning_run_id"),
        },
    )
    return int(cur.lastrowid)


def list_benchmark_runs(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT :limit", {"limit": limit}).fetchall()
    return [dict(r) for r in rows]
