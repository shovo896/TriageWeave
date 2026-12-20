"""Online teacher/student learning. Pseudo-labels are not verified ground truth."""

import copy
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time

from filelock import FileLock
import torch
from torch import nn
from torch.nn import functional as F

LABELS = {
    "category": ("billing", "shipping", "technical", "refund", "general"),
    "sentiment": ("positive", "neutral", "negative"),
    "urgency": ("high", "medium", "low"),
}


class ContinualNetwork(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.shared = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 128), nn.GELU())
        self.heads = nn.ModuleDict({key: nn.Linear(128, len(labels)) for key, labels in LABELS.items()})

    def forward(self, features):
        hidden = self.shared(features)
        return {key: head(hidden) for key, head in self.heads.items()}


class ContinualLearner:
    """Bounded replay, atomic checkpoints, and one writer per model identity.

    Predictions use the previous weights, before learning the current teacher
    response. Only teacher labels enter replay, never the student's own guesses.
    """

    def __init__(self, feature_dim: int, checkpoint: Path, identity: str,
                 min_samples: int = 32, confidence: float = 0.90,
                 capacity: int = 512, steps: int = 4):
        if not 1 <= min_samples <= capacity or not 0 < confidence <= 1 or steps < 1:
            raise ValueError("Invalid continual learning settings")
        self.feature_dim, self.identity = feature_dim, identity
        self.min_samples, self.confidence = min_samples, confidence
        self.capacity, self.steps = capacity, steps
        self.checkpoint = Path(checkpoint)
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._writer = FileLock(str(self.checkpoint) + ".lock")
        self._writer.acquire(timeout=0)
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                self.network = ContinualNetwork(feature_dim)
            self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=0.001)
            self.rng = torch.Generator().manual_seed(42)
            self.memory = []
            self.samples_seen = self.updates = 0
            self.last_loss = None
            self.sleep_cycles = self.sleep_updates = self.last_sleep_samples = 0
            self.last_sleep_at = None
            self.last_feedback_id = self.feedback_updates = 0
            if self.checkpoint.exists():
                state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                if state["format"] != 1 or state["identity"] != identity or state["feature_dim"] != feature_dim:
                    raise ValueError("Continual checkpoint does not match the active model")
                if state["capacity"] != capacity:
                    raise ValueError("Replay capacity differs from saved checkpoint")
                self._restore(state)
        except Exception:
            self._writer.release()
            raise

    def close(self):
        self._writer.release()

    def _state(self):
        return dict(format=1, identity=self.identity, feature_dim=self.feature_dim,
                    capacity=self.capacity, network=self.network.state_dict(),
                    optimizer=self.optimizer.state_dict(), memory=self.memory,
                    samples_seen=self.samples_seen, updates=self.updates,
                    last_loss=self.last_loss, rng=self.rng.get_state(),
                    sleep_cycles=self.sleep_cycles, sleep_updates=self.sleep_updates,
                    last_sleep_samples=self.last_sleep_samples, last_sleep_at=self.last_sleep_at,
                    last_feedback_id=self.last_feedback_id, feedback_updates=self.feedback_updates)

    def _restore(self, state):
        self.network.load_state_dict(state["network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.memory = state["memory"]
        self.samples_seen, self.updates = state["samples_seen"], state["updates"]
        self.last_loss = state["last_loss"]
        self.rng.set_state(state["rng"])
        self.sleep_cycles = state.get("sleep_cycles", 0)
        self.sleep_updates = state.get("sleep_updates", 0)
        self.last_sleep_samples = state.get("last_sleep_samples", 0)
        self.last_sleep_at = state.get("last_sleep_at")
        self.last_feedback_id = state.get("last_feedback_id", 0)
        self.feedback_updates = state.get("feedback_updates", 0)

    def _save(self):
        fd, filename = tempfile.mkstemp(dir=self.checkpoint.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as stream:
                torch.save(self._state(), stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(filename, self.checkpoint)
        finally:
            if os.path.exists(filename):
                os.unlink(filename)

    def status(self):
        with self._lock:
            return dict(enabled=True, mode="automatic_pseudo_labels", samples_seen=self.samples_seen,
                        replay_samples=len(self.memory), training_updates=self.updates,
                        last_training_loss=self.last_loss, min_samples=self.min_samples,
                        confidence_threshold=self.confidence,
                        ready=len(self.memory) >= self.min_samples,
                        checkpoint=str(self.checkpoint), teacher_weights_updated=False,
                        summary_learning=False, verified_accuracy=None,
                        sleep_cycles=self.sleep_cycles, sleep_updates=self.sleep_updates,
                        last_sleep_samples=self.last_sleep_samples, last_sleep_at=self.last_sleep_at,
                        last_feedback_id=self.last_feedback_id, feedback_updates=self.feedback_updates,
                        verified_replay_samples=sum(bool(row.get("verified")) for row in self.memory))

    def infer(self, features):
        with self._lock, torch.no_grad():
            self.network.eval()
            logits = self.network(features.detach().float().cpu().reshape(1, -1))
            scores = {name: head.softmax(-1)[0].max(0) for name, head in logits.items()}
            labels = {name: LABELS[name][int(index)] for name, (_, index) in scores.items()}
            confidence = {name: float(value) for name, (value, _) in scores.items()}
            use_student = len(self.memory) >= self.min_samples and min(confidence.values()) >= self.confidence
            return dict(trained=False, prediction_source="continual" if use_student else "qwen",
                        student_labels=labels, student_confidence=confidence,
                        prediction_revision=self.updates)

    def _train_batch(self, batch):
        x = torch.stack([row["features"] for row in batch])
        y = torch.tensor([row["targets"] for row in batch], dtype=torch.long)
        output = self.network(x)
        # Partial corrections supervise only the fields the reviewer actually supplied.
        loss = x.sum() * 0
        for i, name in enumerate(LABELS):
            weights = torch.tensor([
                row.get("mask", [1, 1, 1])[i] * (3.0 if name in row.get("verified", {}) else 1.0)
                for row in batch
            ])
            loss = loss + (F.cross_entropy(output[name], y[:, i], reduction="none") * weights).sum() / weights.sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite continual learning loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()
        self.last_loss = float(loss.detach())
        self.updates += 1

    def sleep_replay(self, steps=8):
        """Consolidate once per new experience batch; never fabricate samples."""
        if not 1 <= steps <= 32:
            raise ValueError("Sleep steps must be between 1 and 32")
        with self._lock:
            if not self.memory or self.samples_seen <= self.last_sleep_samples:
                return False
            previous = copy.deepcopy(self._state())
            try:
                self.network.train()
                for _ in range(steps):
                    indices = torch.randperm(len(self.memory), generator=self.rng)[:16].tolist()
                    self._train_batch([self.memory[i] for i in indices])
                self.sleep_updates += steps
                self.sleep_cycles += 1
                self.last_sleep_samples = self.samples_seen
                self.last_sleep_at = time.time()
                self._save()
            except Exception:
                self._restore(previous)
                raise
            finally:
                self.network.eval()
            return True

    def process(self, features: torch.Tensor, ticket: str, teacher: dict, *, verified=None, feedback_id=None):
        features = features.detach().to(device="cpu", dtype=torch.float32).reshape(-1).clone()
        if features.numel() != self.feature_dim or not torch.isfinite(features).all():
            raise ValueError("Invalid continual learning features")
        verified = dict(verified or {})
        for name, value in verified.items():
            if name not in LABELS or value not in LABELS[name]:
                raise ValueError("Invalid verified label")
        key = hashlib.sha256(ticket.strip().encode("utf-8")).hexdigest()
        with self._lock:
            if feedback_id is not None and feedback_id <= self.last_feedback_id:
                return dict(trained=False, skip_reason="feedback_already_applied")
            existing_row = next((row for row in self.memory if row["key"] == key), None)
            verified = {**(existing_row.get("verified", {}) if existing_row else {}), **verified}
            labels = {**teacher, **verified}
            targets = [LABELS[name].index(labels[name]) if name in labels else 0 for name in LABELS]
            mask = [int(name in labels) for name in LABELS]
            if not any(mask):
                raise ValueError("At least one training label is required")
            decision = self.infer(features)
            previous = copy.deepcopy(self._state())
            try:
                if feedback_id is not None:
                    # Replace old case-folded replay keys from checkpoints predating feedback support.
                    legacy = hashlib.sha256(ticket.strip().casefold().encode("utf-8")).hexdigest()
                    self.memory = [row for row in self.memory if row["key"] != key
                                   and not (row["key"] == legacy and not row.get("verified"))]
                example = {"key": key, "features": features, "targets": targets, "mask": mask, "verified": verified}
                existing = next((i for i, row in enumerate(self.memory) if row["key"] == key), None)
                if existing is not None:
                    self.memory[existing] = example
                elif len(self.memory) < self.capacity:
                    self.memory.append(example)
                else:
                    # Reservoir replacement preserves a mix of older experiences.
                    if feedback_id is not None:
                        index = next((i for i, row in enumerate(self.memory) if not row.get("verified")), 0)
                    else:
                        index = int(torch.randint(self.samples_seen + 1, (1,), generator=self.rng))
                    if index < self.capacity:
                        self.memory[index] = example
                self.samples_seen += 1
                self.network.train()
                for _ in range(self.steps):
                    indices = torch.randperm(len(self.memory), generator=self.rng)[:15].tolist()
                    batch = [example] + [self.memory[i] for i in indices]
                    self._train_batch(batch)
                if feedback_id is not None:
                    self.last_feedback_id = feedback_id
                    self.feedback_updates += 1
                self._save()
            except Exception:
                self._restore(previous)
                raise
            finally:
                self.network.eval()
            decision["trained"] = True
            return dict(**decision,
                        samples_seen=self.samples_seen, training_updates=self.updates,
                        training_loss=self.last_loss)
