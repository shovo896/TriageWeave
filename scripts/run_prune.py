import json
from app.config import settings
from app.database import get_connection, init_db
from app.repository import get_dataset_samples
from app.model_loader import load_qwen_cpu
from app.pruner import prune_qwen3_mlp, save_pruned_model


def main():
    init_db()
    with get_connection() as conn:
        calibration_texts = [row["ticket_text"] for row in get_dataset_samples(conn, "calibration")]
    if not calibration_texts:
        raise SystemExit("Calibration dataset is empty. Add calibration samples to dataset_samples first.")
    print(f"Loading base model: {settings.base_model_id} (CPU threads={settings.cpu_threads})")
    tokenizer, model = load_qwen_cpu(settings.base_model_id)

    print(f"Running GLU-aware activation pruning (ratio={settings.prune_ratio})...")
    report = prune_qwen3_mlp(
        model=model,
        tokenizer=tokenizer,
        prune_ratio=settings.prune_ratio,
        method="activation",
        calibration_texts=calibration_texts,
        alignment=settings.prune_alignment,
    )

    print(f"Saving pruned model to: {settings.pruned_model_dir}")
    save_pruned_model(model, tokenizer, settings.pruned_model_dir)

    print("\n=== PRUNING REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
