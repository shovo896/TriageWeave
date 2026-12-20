import sqlite3
from typing import Any


# ---------- Dataset Samples ----------

def insert_dataset_sample(conn: sqlite3.Connection, sample: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO dataset_samples (ticket_text, category, sentiment, urgency, split, language)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            sample["ticket_text"].strip(),
            sample["category"],
            sample["sentiment"],
            sample["urgency"],
            sample["split"],
            sample.get("language", "en"),
        ),
    )
    return int(cur.lastrowid)


def bulk_insert_dataset_samples(conn: sqlite3.Connection, samples: list[dict[str, Any]]) -> int:
    before = conn.execute("SELECT COUNT(*) FROM dataset_samples").fetchone()[0]
    conn.executemany(
        """
        INSERT OR IGNORE INTO dataset_samples
            (ticket_text, category, sentiment, urgency, split, language)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                s["ticket_text"].strip(),
                s["category"],
                s["sentiment"],
                s["urgency"],
                s["split"],
                s.get("language", "en"),
            )
            for s in samples
        ],
    )
    after = conn.execute("SELECT COUNT(*) FROM dataset_samples").fetchone()[0]
    return int(after - before)


def get_dataset_samples(conn: sqlite3.Connection, split: str | None = None) -> list[dict[str, Any]]:
    if split:
        rows = conn.execute(
            "SELECT * FROM dataset_samples WHERE split = ? ORDER BY id ASC",
            (split,),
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
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ticket_text,
            res.category,
            res.sentiment,
            res.urgency,
            res.summary,
            prediction.get("raw_output"),
            int(prediction["json_valid"]),
            prediction["latency_ms"],
            prediction["tokens_generated"],
            prediction["tokens_per_sec"],
            prediction["model_variant"],
            model_path,
        ),
    )
    return int(cur.lastrowid)


def _format_log_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["json_valid"] = bool(data["json_valid"])
    return data


def list_triage_logs(
    conn: sqlite3.Connection, limit: int = 20, model_variant: str | None = None
) -> list[dict[str, Any]]:
    if model_variant:
        rows = conn.execute(
            "SELECT * FROM triage_logs WHERE model_variant = ? ORDER BY id DESC LIMIT ?",
            (model_variant, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM triage_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_format_log_row(r) for r in rows]


def get_triage_log(conn: sqlite3.Connection, log_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM triage_logs WHERE id = ?", (log_id,)).fetchone()
    return _format_log_row(row) if row else None


def delete_triage_log(conn: sqlite3.Connection, log_id: int) -> bool:
    cur = conn.execute("DELETE FROM triage_logs WHERE id = ?", (log_id,))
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
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run["method"],
            run["base_model_id"],
            run["output_dir"],
            run["calibration_count"],
            run["prune_ratio"],
            run["old_intermediate_size"],
            run["new_intermediate_size"],
            run["params_before_m"],
            run["params_after_m"],
            run["params_removed_m"],
            run["total_reduction_pct"],
        ),
    )
    return int(cur.lastrowid)


def get_latest_pruning_run(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM pruning_runs ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def list_pruning_runs(conn: sqlite3.Connection, limit: int = 10) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM pruning_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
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
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run["model_variant"],
            run["model_path"],
            run["eval_count"],
            run["total_params_m"],
            run["intermediate_size"],
            run.get("disk_mb"),
            run["avg_latency_ms"],
            run["avg_tokens_per_sec"],
            run["json_valid_pct"],
            run["category_acc_pct"],
            run["urgency_acc_pct"],
            run["sentiment_acc_pct"],
            run.get("pruning_run_id"),
        ),
    )
    return int(cur.lastrowid)


def list_benchmark_runs(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]