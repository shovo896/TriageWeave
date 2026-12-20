import json
from app.config import settings
from app.database import get_connection, init_db
from app.repository import get_dataset_samples
from app.evaluator import benchmark_engine
from app.model_loader import QwenTriageEngine


def main():
    init_db()
    with get_connection() as conn:
        eval_samples = get_dataset_samples(conn, "eval")
    if not eval_samples:
        raise SystemExit("Evaluation dataset is empty. Add eval samples to dataset_samples first.")
    if not settings.pruned_model_dir.exists():
        raise SystemExit("Pruned model is missing. Run python -m scripts.run_prune first.")
    print("Benchmarking BASE model...")
    base_engine = QwenTriageEngine(settings.base_model_id, model_variant="base")
    base_report = benchmark_engine(base_engine, eval_samples)

    print("\nBenchmarking PRUNED model...")
    pruned_engine = QwenTriageEngine(str(settings.pruned_model_dir), model_variant="pruned")
    pruned_report = benchmark_engine(pruned_engine, eval_samples)

    speedup = round(
        (base_report["avg_latency_ms"] - pruned_report["avg_latency_ms"])
        / max(base_report["avg_latency_ms"], 1e-6)
        * 100,
        2,
    )
    summary = {
        "base": {k: v for k, v in base_report.items() if k != "samples"},
        "pruned": {k: v for k, v in pruned_report.items() if k != "samples"},
        "latency_change_pct_positive_is_faster": speedup,
    }
    print("\n=== BASE vs PRUNED COMPARISON ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
