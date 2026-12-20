import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from filelock import Timeout
import torch
from torch import nn

from app.continual import ContinualLearner
from app.database import get_connection, init_db
from app.model_loader import QwenTriageEngine, extract_json_safely
from app.repository import save_triage_log

LABEL = dict(category="billing", sentiment="negative", urgency="high", summary="Duplicate charge")


class ContinualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "student.pt"

    def learner(self, **kwargs):
        learner = ContinualLearner(4, self.path, "test-teacher", **kwargs)
        self.addCleanup(learner.close)
        return learner

    def test_real_gradient_updates_and_lower_loss(self):
        learner = self.learner()
        before = [p.detach().clone() for p in learner.network.parameters()]
        first = learner.process(torch.tensor([1., 0., 0., 0.]), "Duplicate charge", LABEL)
        for _ in range(12):
            last = learner.process(torch.tensor([1., 0., 0., 0.]), "Duplicate charge", LABEL)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, learner.network.parameters())))
        self.assertLess(last["training_loss"], first["training_loss"])
        self.assertEqual(learner.samples_seen, 13)
        self.assertEqual(len(learner.memory), 1)
        self.assertFalse(learner.status()["ready"])

    def test_restart_preserves_weights_optimizer_and_replay(self):
        learner = self.learner()
        features = torch.tensor([1., 2., 3., 4.])
        learner.process(features, "First ticket", LABEL)
        learner.close()
        restored = self.learner()
        self.assertEqual(restored.samples_seen, 1)
        self.assertEqual(restored.updates, 4)
        self.assertTrue(torch.equal(learner.rng.get_state(), restored.rng.get_state()))
        for a, b in zip(learner.network.parameters(), restored.network.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(restored.optimizer.state)
        restored.process(features, "Second ticket", LABEL)
        self.assertEqual(restored.samples_seen, 2)

    def test_bounded_replay_and_prediction_before_current_update(self):
        learner = self.learner(capacity=3, min_samples=1, confidence=0.01)
        first = learner.process(torch.ones(4), "one", LABEL)
        self.assertEqual(first["prediction_source"], "qwen")
        second = learner.process(torch.ones(4), "two", LABEL)
        self.assertEqual(second["prediction_source"], "continual")
        for index in range(12):
            learner.process(torch.ones(4), f"next {index}", LABEL)
        self.assertEqual(len(learner.memory), 3)

    def test_invalid_features_and_labels_do_not_train(self):
        learner = self.learner()
        for features in (torch.zeros(3), torch.full((4,), float("nan"))):
            with self.assertRaises(ValueError):
                learner.process(features, "ticket", LABEL)
        with self.assertRaises(ValueError):
            learner.process(torch.ones(4), "ticket", dict(LABEL, category="unknown"))
        self.assertEqual(learner.updates, 0)
        self.assertFalse(self.path.exists())

    def test_failed_checkpoint_rolls_back_update(self):
        learner = self.learner()
        learner.process(torch.ones(4), "one", LABEL)
        previous = [p.detach().clone() for p in learner.network.parameters()]
        with patch.object(learner, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                learner.process(torch.zeros(4), "two", LABEL)
        self.assertEqual(learner.samples_seen, 1)
        self.assertEqual(len(learner.memory), 1)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(previous, learner.network.parameters())))

    def test_single_writer_and_checkpoint_identity(self):
        learner = self.learner()
        with self.assertRaises(Timeout):
            ContinualLearner(4, self.path, "test-teacher")
        learner.process(torch.ones(4), "one", LABEL)
        learner.close()
        with self.assertRaises(ValueError):
            ContinualLearner(4, self.path, "different-teacher")

    def test_strict_teacher_validation(self):
        for raw in ('{}', '[]', 'not json', '{"category":"billing"}',
                    json.dumps(dict(LABEL, summary="")), json.dumps(dict(LABEL, extra="bad"))):
            self.assertFalse(extract_json_safely(raw)[1], raw)
        self.assertTrue(extract_json_safely(json.dumps(LABEL))[1])

    def test_sleep_updates_weights_without_inventing_experiences_and_resumes(self):
        learner = self.learner()
        self.assertFalse(learner.sleep_replay())
        learner.process(torch.tensor([1., 2., 3., 4.]), "One ticket", LABEL)
        before = [p.detach().clone() for p in learner.network.parameters()]
        self.assertTrue(learner.sleep_replay())
        self.assertEqual(learner.samples_seen, 1)
        self.assertEqual(learner.updates, 12)
        self.assertEqual(learner.sleep_cycles, 1)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, learner.network.parameters())))
        self.assertFalse(learner.sleep_replay())
        learner.close()
        restored = self.learner()
        self.assertEqual(restored.sleep_cycles, 1)
        self.assertFalse(restored.sleep_replay())

    def test_sleep_checkpoint_failure_rolls_back(self):
        learner = self.learner()
        learner.process(torch.ones(4), "One ticket", LABEL)
        with patch.object(learner, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                learner.sleep_replay()
        self.assertEqual(learner.updates, 4)
        self.assertEqual(learner.sleep_cycles, 0)
        self.assertEqual(learner.last_sleep_samples, 0)

    def test_engine_auto_learns_without_changing_teacher_and_persists_audit(self):
        class Tokenizer:
            eos_token_id = 0
            raw = json.dumps(LABEL)

            def apply_chat_template(self, *args, **kwargs):
                return "prompt"

            def __call__(self, *args, **kwargs):
                return dict(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3))

            def decode(self, *args, **kwargs):
                return self.raw

        class Teacher(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(8, 4)

            def get_input_embeddings(self):
                return self.embedding

            def generate(self, input_ids, **kwargs):
                return torch.cat([input_ids, torch.tensor([[4, 5]])], dim=1)

        engine = QwenTriageEngine.__new__(QwenTriageEngine)
        engine.model_path, engine.model_variant = "test-teacher", "test"
        engine.tokenizer, engine.model = Tokenizer(), Teacher()
        engine._lock, engine.learner = threading.Lock(), self.learner()
        engine._tokenizer_lock = threading.Lock()
        before = engine.model.embedding.weight.detach().clone()
        result = engine.predict("Duplicate charge")
        self.assertTrue(result["continual_learning"]["trained"])
        self.assertEqual(engine.learner.samples_seen, 1)
        self.assertTrue(torch.equal(before, engine.model.embedding.weight))
        self.assertIsNone(engine.model.embedding.weight.grad)
        count = engine.learner.samples_seen
        cached = engine.relabel_cached("Duplicate charge", dict(result))
        self.assertFalse(cached["continual_learning"]["trained"])
        self.assertEqual(engine.learner.samples_seen, count)
        self.assertEqual(cached["continual_learning"]["prediction_revision"], engine.learner.updates)
        database = Path(self.temp.name) / "test.db"
        init_db(database)
        with get_connection(database) as conn:
            log_id = save_triage_log(conn, "Duplicate charge", result, engine.model_path)
            audit = conn.execute("SELECT * FROM triage_learning WHERE log_id = :id", {"id": log_id}).fetchone()
            self.assertEqual(json.loads(audit["teacher_result"])["category"], "billing")
            self.assertTrue(json.loads(audit["learning_details"])["trained"])
        engine.tokenizer.raw = '{}'
        result = engine.predict("Malformed output")
        self.assertFalse(result["continual_learning"]["trained"])
        self.assertEqual(engine.learner.samples_seen, 1)


if __name__ == "__main__":
    unittest.main()
