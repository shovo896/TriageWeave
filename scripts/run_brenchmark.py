import json
from app.config import settings
from app.evaluator import benchmark_engine
from app.model_loader import QwenTriageEngine


def main():
    print("Benchmarking BASE model...")
    base_engine = QwenTriageEngine(settings.base_model_id, model_variant="base")
    base_report = benchmark_engine(base_engine)

    print("\nBenchmarking PRUNED model...")
    pruned_engine = QwenTriageEngine(str(settings.pruned_model_dir), model_variant="pruned")
    pruned_report = benchmark_engine(pruned_engine)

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