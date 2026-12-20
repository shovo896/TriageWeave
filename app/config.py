import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    base_model_id: str = os.getenv("BASE_MODEL_ID", "Qwen/Qwen3-0.6B")
    pruned_model_dir: Path = Path(
        os.getenv("PRUNED_MODEL_DIR", str(BASE_DIR / "artifacts" / "qwen3-0.6b-pruned-20p"))
    )
    active_model_path: str = os.getenv("ACTIVE_MODEL_PATH", "Qwen/Qwen3-0.6B")
    model_variant: str = os.getenv("MODEL_VARIANT", "base")
    db_path: Path = Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "triage.db")))
    cpu_threads: int = int(os.getenv("CPU_THREADS", str(max(1, (os.cpu_count() or 4) // 2))))
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "128"))
    prune_ratio: float = float(os.getenv("PRUNE_RATIO", "0.20"))
    prune_alignment: int = 16
    continual_enabled: bool = os.getenv("CONTINUAL_ENABLED", "true").lower() == "true"
    continual_dir: Path = Path(os.getenv("CONTINUAL_DIR", str(BASE_DIR / "artifacts" / "continual")))
    continual_min_samples: int = int(os.getenv("CONTINUAL_MIN_SAMPLES", "32"))
    continual_confidence: float = float(os.getenv("CONTINUAL_CONFIDENCE", "0.90"))
    cache_ttl_seconds: float = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
    cache_stale_seconds: float = float(os.getenv("CACHE_STALE_SECONDS", "86400"))
    sleep_enabled: bool = os.getenv("SLEEP_LEARNING_ENABLED", "true").lower() == "true"
    sleep_idle_seconds: float = float(os.getenv("SLEEP_IDLE_SECONDS", "30"))
    sleep_interval_seconds: float = float(os.getenv("SLEEP_INTERVAL_SECONDS", "60"))


settings = Settings()
