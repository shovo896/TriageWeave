import tempfile
import threading
import unittest
from pathlib import Path

import torch

from app.continual import ContinualLearner
from app.database import get_connection, init_db
from app.feedback import FeedbackManager
from app.schemas import FeedbackRequest, TriageResult


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "triage.db"
        init_db(self.db)
        with get_connection(self.db) as conn:
            conn.execute("INSERT INTO triage_logs (ticket_text, category, sentiment, urgency, summary, json_valid, latency_ms, tokens_generated, tokens_per_sec, model_variant, model_path) VALUES ('Charged twice', 'technical', 'negative', 'high', 'Double charge', 1, 1, 1, 1, 'base', 'test')")
        self.checkpoint = Path(self.temp.name) / "student.pt"
        self.learner = ContinualLearner(4, self.checkpoint, "test")
        self.addCleanup(self.learner.close)
        self.engine = type("Engine", (), {})()
        self.engine.learner = self.learner
        self.engine.learn_feedback = lambda ticket, labels, fid: self.learner.process(torch.ones(4), ticket, labels, verified=labels, feedback_id=fid)
        self.manager = FeedbackManager(self.engine, self.db)

    def test_partial_correction_is_durable_and_idempotent(self):
        result = self.manager.submit(1, FeedbackRequest(category="refund"))
        self.assertEqual(result["verified_labels"], {"category": "refund"})
        self.assertTrue(result["applied_to_network"])
        self.assertEqual(self.learner.memory[0]["mask"], [1, 0, 0])
        self.assertEqual(self.learner.memory[0]["targets"][0], 3)
        seen = self.learner.samples_seen
        self.manager.submit(1, FeedbackRequest(category="refund"))
        self.assertEqual(self.learner.samples_seen, seen)
        with get_connection(self.db) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM feedback_events").fetchone()[0], 1)

    def test_correction_overrides_response_and_survives_manager_restart(self):
        self.manager.submit(1, FeedbackRequest(category="refund"))
        new_manager = FeedbackManager(self.engine, self.db)
        result = TriageResult(category="technical", sentiment="negative", urgency="high", summary="Double charge")
        output = new_manager.apply("Charged twice", {"result": result, "continual_learning": {"prediction_source": "qwen"}})
        self.assertEqual(output["result"].category, "refund")
        self.assertEqual(output["continual_learning"]["prediction_source"], "human_feedback")

    def test_later_confirmation_merges_and_replaces_partial_labels(self):
        self.manager.submit(1, FeedbackRequest(category="refund"))
        result = self.manager.submit(1, FeedbackRequest(is_correct=True))
        self.assertEqual(result["verified_labels"], dict(category="technical", sentiment="negative", urgency="high"))
        self.assertEqual(self.learner.memory[0]["mask"], [1, 1, 1])

    def test_pending_training_replayed_after_failure(self):
        old = self.engine.learn_feedback
        self.engine.learn_feedback = lambda *args: (_ for _ in ()).throw(OSError("checkpoint unavailable"))
        pending = self.manager.submit(1, FeedbackRequest(category="refund"))
        self.assertEqual(pending["training_status"], "pending")
        self.assertEqual(self.manager.labels("Charged twice"), {"category": "refund"})
        self.engine.learn_feedback = old
        self.manager.sync(force=True)
        self.assertEqual(self.manager.get(1)["training_status"], "applied")

    def test_invalid_and_unknown_log(self):
        for data in ({}, {"is_correct": True, "category": "refund"}, {"category": "invalid"}):
            with self.assertRaises(ValueError):
                FeedbackRequest(**data)
        with self.assertRaises(LookupError):
            self.manager.submit(999, FeedbackRequest(category="refund"))


if __name__ == "__main__":
    unittest.main()
