import statistics
from pathlib import Path
from typing import Any

from app.model_loader import QwenTriageEngine


def dir_size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def benchmark_engine(engine: QwenTriageEngine, eval_samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not eval_samples:
        raise ValueError("Eval dataset is empty. Run: python -m scripts.seed_db")

    # Warmup run to avoid cold-start CPU skew
    _ = engine.predict(eval_samples[0]["ticket_text"])

    latencies, tps_list = [], []
    json_ok = cat_ok = urg_ok = sent_ok = 0
    samples = []

    for row in eval_samples:
        out = engine.predict(row["ticket_text"])
        res = out["result"]
        latencies.append(out["latency_ms"])
        tps_list.append(out["tokens_per_sec"])
        json_ok += int(out["json_valid"])
        cat_ok += int(res.category == row["category"])
        urg_ok += int(res.urgency == row["urgency"])
        sent_ok += int(res.sentiment == row["sentiment"])
        samples.append(
            {
                "ticket": row["ticket_text"],
                "expected": {
                    "category": row["category"],
                    "sentiment": row["sentiment"],
                    "urgency": row["urgency"],
                },
                "predicted": res.model_dump(),
                "json_valid": out["json_valid"],
                "latency_ms": out["latency_ms"],
            }
        )

    meta = engine.metadata()
    n = len(eval_samples)
    return {
        "model_variant": meta["model_variant"],
        "model_path": meta["model_path"],
        "eval_count": n,
        "total_params_m": meta["total_params_millions"],
        "intermediate_size": meta["intermediate_size"],
        "disk_mb": dir_size_mb(Path(engine.model_path)),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "avg_tokens_per_sec": round(statistics.mean(tps_list), 2),
        "json_valid_pct": round((json_ok / n) * 100, 1),
        "category_acc_pct": round((cat_ok / n) * 100, 1),
        "urgency_acc_pct": round((urg_ok / n) * 100, 1),
        "sentiment_acc_pct": round((sent_ok / n) * 100, 1),
        "samples": samples,
    }