import json
from app.config import settings
from app.evaluator import CALIBRATION_TICKETS
from app.model_loader import load_qwen_cpu
from app.pruner import prune_qwen3_mlp, save_pruned_model


def main():
    print(f"Loading base model: {settings.base_model_id} (CPU threads={settings.cpu_threads})")
    tokenizer, model = load_qwen_cpu(settings.base_model_id)

    print(f"Running GLU-aware activation pruning (ratio={settings.prune_ratio})...")
    report = prune_qwen3_mlp(
        model=model,
        tokenizer=tokenizer,
        prune_ratio=settings.prune_ratio,
        method="activation",
        calibration_texts=CALIBRATION_TICKETS,
        alignment=settings.prune_alignment,
    )

    print(f"Saving pruned model to: {settings.pruned_model_dir}")
    save_pruned_model(model, tokenizer, settings.pruned_model_dir)

    print("\n=== PRUNING REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()