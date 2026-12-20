import json
import hashlib
import logging
import re
import time
import threading
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings
from app.continual import ContinualLearner
from app.schemas import TriageResult

SYSTEM_PROMPT = (
    "You are a customer support ticket triage engine. "
    "Respond ONLY with valid minified JSON containing exactly these keys:\n"
    '{"category": "billing|shipping|technical|refund|general", '
    '"sentiment": "positive|neutral|negative", '
    '"urgency": "high|medium|low", '
    '"summary": "one short sentence"}'
)

VALID_CATEGORIES = {"billing", "shipping", "technical", "refund", "general"}
VALID_SENTIMENTS = {"positive", "neutral", "negative"}
VALID_URGENCY = {"high", "medium", "low"}


def load_qwen_cpu(model_path: str, cpu_threads: int = settings.cpu_threads):
    torch.set_num_threads(cpu_threads)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,  # Most reliable & compatible across standard CPUs
    )
    model.to("cpu")
    model.eval()
    return tokenizer, model


def extract_json_safely(raw_text: str) -> tuple[TriageResult, bool]:
    """Parse JSON safely; return fallback + False if pruning degraded formatting."""
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        return (
            TriageResult(
                category="general",
                sentiment="neutral",
                urgency="medium",
                summary=raw_text.strip()[:120] or "Unable to parse output",
            ),
            False,
        )
    try:
        data = json.loads(match.group(0))
        if not isinstance(data, dict):
            raise ValueError("Response must be a JSON object")
        cat = str(data.get("category", "general")).lower().strip()
        sent = str(data.get("sentiment", "neutral")).lower().strip()
        urg = str(data.get("urgency", "medium")).lower().strip()
        summary = str(data.get("summary", "")).strip() or "No summary generated."

        valid = (
            set(data) == {"category", "sentiment", "urgency", "summary"}
            and all(isinstance(value, str) for value in data.values())
            and bool(data["summary"].strip())
            and cat in VALID_CATEGORIES and sent in VALID_SENTIMENTS and urg in VALID_URGENCY
        )
        return (
            TriageResult(
                category=cat if cat in VALID_CATEGORIES else "general",
                sentiment=sent if sent in VALID_SENTIMENTS else "neutral",
                urgency=urg if urg in VALID_URGENCY else "medium",
                summary=summary[:200],
            ),
            valid,
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return (
            TriageResult(
                category="general",
                sentiment="neutral",
                urgency="medium",
                summary=raw_text.strip()[:120] or "Malformed JSON output",
            ),
            False,
        )


class QwenTriageEngine:
    def __init__(self, model_path: str, model_variant: str = "base", continual_enabled: bool = False):
        self.model_path = model_path
        self.model_variant = model_variant
        self.tokenizer, self.model = load_qwen_cpu(model_path)
        model_files = Path(model_path)
        stamps = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                  for p in sorted(model_files.glob("*")) if p.suffix in {".json", ".safetensors"}] if model_files.is_dir() else []
        self._cache_identity = hashlib.sha256(json.dumps(
            [model_path, model_variant, stamps, SYSTEM_PROMPT, settings.max_new_tokens,
             settings.continual_min_samples, settings.continual_confidence, continual_enabled, "cache-v1"]
        ).encode()).hexdigest()
        self._lock = threading.Lock()  # Prevents CPU thread thrashing under concurrent API calls
        self._tokenizer_lock = threading.Lock()
        self.learner = None
        if continual_enabled:
            dimension = self.model.get_input_embeddings().embedding_dim
            identity = f"mean-token-embedding-v1|{model_path}|{model_variant}|{dimension}"
            filename = hashlib.sha256(identity.encode()).hexdigest()[:16] + ".pt"
            self.learner = ContinualLearner(
                dimension, settings.continual_dir / filename, identity,
                min_samples=settings.continual_min_samples,
                confidence=settings.continual_confidence,
            )

    def close(self):
        if self.learner is not None:
            self.learner.close()

    def learning_status(self):
        return self.learner.status() if self.learner else {"enabled": False}

    def cache_namespace(self):
        # Cache expensive teacher generation; recompute cheap student labels on hits.
        return self._cache_identity

    def _ticket_features(self, ticket_text):
        with self._tokenizer_lock:
            ticket_inputs = self.tokenizer(ticket_text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            embeddings = self.model.get_input_embeddings()(ticket_inputs["input_ids"])
            mask = ticket_inputs["attention_mask"].unsqueeze(-1)
            return ((embeddings * mask).sum(1) / mask.sum(1).clamp_min(1))[0]

    def relabel_cached(self, ticket_text, output):
        teacher = output.get("teacher_result") or output["result"]
        output["result"] = teacher.model_copy(deep=True)
        learning = {"enabled": self.learner is not None, "trained": False,
                    "prediction_source": "qwen", "skip_reason": "cache_hit"}
        if self.learner is not None:
            try:
                features = self._ticket_features(ticket_text)
                learning.update(self.learner.infer(features))
                if learning["prediction_source"] == "continual":
                    output["result"] = teacher.model_copy(update=learning["student_labels"])
            except Exception:
                logging.getLogger(__name__).exception("Cached student inference failed; using saved teacher labels")
                learning["error"] = "student_inference_failed"
        output["continual_learning"] = learning
        return output

    def sleep_learn(self):
        with self._lock:
            return self.learner.sleep_replay() if self.learner else False

    def learn_feedback(self, ticket, labels, feedback_id):
        if self.learner is None:
            return {"trained": False}
        with self._lock:
            return self.learner.process(self._ticket_features(ticket), ticket, labels,
                                        verified=labels, feedback_id=feedback_id)

    def metadata(self) -> dict[str, Any]:
        total_params = sum(p.numel() for p in self.model.parameters())
        return {
            "model_path": self.model_path,
            "model_variant": self.model_variant,
            "total_params_millions": round(total_params / 1e6, 2),
            "intermediate_size": int(self.model.config.intermediate_size),
            "num_layers": int(self.model.config.num_hidden_layers),
            "device": str(next(self.model.parameters()).device),
        }

    def predict(self, ticket_text: str, max_new_tokens: int = settings.max_new_tokens, *, learn: bool = True) -> dict[str, Any]:
        # Serialize generation, student prediction and online update as one operation.
        with self._lock:
            return self._predict(ticket_text, max_new_tokens, learn=learn)

    def _predict(self, ticket_text: str, max_new_tokens: int, *, learn: bool = True) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Ticket: {ticket_text}"},
        ]
        # Hard-disable thinking mode for fast direct JSON on CPU
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        with self._tokenizer_lock:
            inputs = self.tokenizer(prompt, return_tensors="pt")
        input_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            start = time.perf_counter()
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.2,  # Low-variance sampling; Qwen3 non-thinking uses top_p=0.8, top_k=20
                top_p=0.8,
                top_k=20,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            elapsed_s = time.perf_counter() - start

        new_tokens = generated[0][input_len:]
        tokens_generated = int(new_tokens.shape[0])
        raw_output = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        result, json_valid = extract_json_safely(raw_output)

        teacher_result = result.model_copy(deep=True)
        learning = {"enabled": self.learner is not None, "trained": False, "prediction_source": "qwen"}
        if self.learner is not None and json_valid:
            learning_start = time.perf_counter()
            try:
                # Frozen embeddings provide features; gradients update only the small student.
                features = self._ticket_features(ticket_text)
                if learn:
                    lookup = getattr(self, "verified_lookup", None)
                    verified = lookup(ticket_text) if lookup else {}
                    learning.update(self.learner.process(features, ticket_text, teacher_result.model_dump(), verified=verified))
                else:
                    learning.update(self.learner.infer(features))
                    learning["skip_reason"] = "cache_refresh"
                if learning["prediction_source"] == "continual":
                    result = result.model_copy(update=learning["student_labels"])
            except Exception:
                logging.getLogger(__name__).exception("Continual learning update failed; returning Qwen response")
                learning.update(trained=False, error="update_failed", prediction_source="qwen")
            learning["latency_ms"] = round((time.perf_counter() - learning_start) * 1000, 2)
        elif self.learner is not None:
            learning["skip_reason"] = "invalid_teacher_response"

        return {
            "result": result,
            "json_valid": json_valid,
            "latency_ms": round(elapsed_s * 1000.0, 2),
            "tokens_generated": tokens_generated,
            "tokens_per_sec": round(tokens_generated / max(elapsed_s, 1e-6), 2),
            "model_variant": self.model_variant,
            "raw_output": raw_output,
            "teacher_result": teacher_result,
            "continual_learning": learning,
        }
