import json
import re
import time
import threading
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings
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
        cat = str(data.get("category", "general")).lower().strip()
        sent = str(data.get("sentiment", "neutral")).lower().strip()
        urg = str(data.get("urgency", "medium")).lower().strip()
        summary = str(data.get("summary", "")).strip() or "No summary generated."

        valid = cat in VALID_CATEGORIES and sent in VALID_SENTIMENTS and urg in VALID_URGENCY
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
    def __init__(self, model_path: str, model_variant: str = "base"):
        self.model_path = model_path
        self.model_variant = model_variant
        self.tokenizer, self.model = load_qwen_cpu(model_path)
        self._lock = threading.Lock()  # Prevents CPU thread thrashing under concurrent API calls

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

    def predict(self, ticket_text: str, max_new_tokens: int = settings.max_new_tokens) -> dict[str, Any]:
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
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_len = inputs["input_ids"].shape[1]

        with self._lock, torch.inference_mode():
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

        return {
            "result": result,
            "json_valid": json_valid,
            "latency_ms": round(elapsed_s * 1000.0, 2),
            "tokens_generated": tokens_generated,
            "tokens_per_sec": round(tokens_generated / max(elapsed_s, 1e-6), 2),
            "model_variant": self.model_variant,
            "raw_output": raw_output,
        }