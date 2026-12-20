from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time
import unittest

from app.cache import ResponseCache
from app.database import get_connection, init_db
from app.repository import save_triage_log
from app.schemas import TriageResult
from app.service import TriageService


class FakeEngine:
    def __init__(self):
        self.revision = self.calls = self.trained = self.slept = 0
        self.valid = True
        self.model_version = 1

    def cache_namespace(self):
        return f"teacher-v{self.model_version}"

    def relabel_cached(self, ticket, output):
        output["continual_learning"] = {"trained": False, "prediction_revision": self.revision}
        return output

    def predict(self, ticket, *, learn=True):
        time.sleep(0.01)
        self.calls += 1
        if learn and self.valid:
            self.trained += 1
            self.revision += 1
        result = TriageResult(category="billing", sentiment="negative", urgency="high", summary=ticket)
        return dict(result=result, teacher_result=result, json_valid=self.valid, latency_ms=1000,
                    tokens_generated=20, tokens_per_sec=20, model_variant="test", raw_output=result.model_dump_json(),
                    continual_learning={"trained": learn and self.valid, "prediction_source": "qwen"})

    def sleep_learn(self):
        self.slept += 1
        self.revision += 1


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "triage.db"
        init_db(self.db)
        self.now = 1000.
        self.engine = FakeEngine()
        self.cache = self.new_cache()
        self.service = self.new_service(self.cache)

    def new_cache(self, **kwargs):
        return ResponseCache(self.db, ttl=10, stale_ttl=100, clock=lambda: self.now, **kwargs)

    def new_service(self, cache, **kwargs):
        service = TriageService(self.engine, cache, start_worker=False, **kwargs)
        self.addCleanup(service.close)
        return service

    def log(self, output, ticket="Duplicate charge"):
        with get_connection(self.db) as conn:
            return save_triage_log(conn, ticket, output, "test-model")

    def test_memory_hit_does_not_train_and_gets_new_log(self):
        first = self.service.predict("Duplicate charge")
        first_id = self.log(first)
        second = self.service.predict("Duplicate charge")
        second_id = self.log(second)
        self.assertFalse(first["cache"]["hit"])
        self.assertEqual(second["cache"]["layer"], "memory")
        self.assertFalse(second["continual_learning"]["trained"])
        self.assertEqual(second["tokens_generated"], 0)
        self.assertEqual(self.engine.trained, 1)
        self.assertNotEqual(first_id, second_id)

    def test_sqlite_survives_service_restart(self):
        self.service.predict("Duplicate charge")
        restarted = self.new_service(self.new_cache())
        output = restarted.predict("Duplicate charge")
        self.assertEqual(output["cache"]["layer"], "sqlite")
        self.assertEqual(self.engine.calls, 1)

    def test_history_returns_immediately_then_refreshes_without_training(self):
        self.log(self.service.predict("Duplicate charge"))
        self.now += 11
        output = self.service.predict("Duplicate charge")
        self.assertEqual(output["cache"]["layer"], "history")
        self.assertTrue(output["cache"]["stale"])
        self.assertTrue(output["cache"]["refresh_queued"])
        self.assertEqual(self.engine.calls, 1)
        self.service.predict("Duplicate charge")
        self.assertEqual(self.service.status()["pending_refreshes"], 1)
        self.service.maintenance_once()
        self.assertEqual(self.engine.calls, 2)
        self.assertEqual(self.engine.trained, 1)
        refreshed = self.service.predict("Duplicate charge")
        self.assertEqual(refreshed["cache"]["layer"], "memory")
        self.assertFalse(refreshed["cache"]["stale"])

    def test_history_has_hard_expiry_and_hits_do_not_extend_it(self):
        self.log(self.service.predict("Duplicate charge"))
        self.now += 11
        self.log(self.service.predict("Duplicate charge"))
        self.now += 90
        output = self.service.predict("Duplicate charge")
        self.assertFalse(output["cache"]["hit"])
        self.assertEqual(self.engine.calls, 2)

    def test_model_revision_invalidates_all_layers(self):
        self.log(self.service.predict("Duplicate charge"))
        self.engine.model_version += 1
        output = self.service.predict("Duplicate charge")
        self.assertFalse(output["cache"]["hit"])

    def test_sleep_uses_current_student_without_discarding_teacher_cache(self):
        self.service.predict("Duplicate charge")
        self.engine.sleep_learn()
        output = self.service.predict("Duplicate charge")
        self.assertTrue(output["cache"]["hit"])
        self.assertEqual(output["continual_learning"]["prediction_revision"], self.engine.revision)
        self.assertEqual(self.engine.calls, 1)

    def test_simultaneous_identical_misses_generate_once(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            responses = list(pool.map(self.service.predict, ["Duplicate charge"] * 6))
        self.assertEqual(self.engine.calls, 1)
        self.assertEqual(self.engine.trained, 1)
        self.assertEqual(sum(result["cache"]["hit"] for result in responses), 5)

    def test_invalid_response_is_never_cached(self):
        self.engine.valid = False
        self.log(self.service.predict("Duplicate charge"))
        second = self.service.predict("Duplicate charge")
        self.assertFalse(second["cache"]["hit"])
        self.assertEqual(self.engine.calls, 2)

    def test_exact_keys_preserve_meaning_and_memory_disk_are_bounded(self):
        self.assertNotEqual(self.cache.key("ID Abc", "v1"), self.cache.key("ID abc", "v1"))
        self.assertNotEqual(self.cache.key("Please refund", "v1"), self.cache.key("Do not refund", "v1"))
        cache = self.new_cache(memory_limit=1, disk_limit=2)
        output = self.engine.predict("test")
        for index in range(4):
            self.now += 1
            cache.put(str(index), "fixed", output)
        self.assertEqual(cache.status()["memory_entries"], 1)
        self.assertEqual(cache.status()["sqlite_entries"], 2)

    def test_sleep_only_when_idle_and_does_not_run_during_foreground_work(self):
        self.service._active = 1
        self.service._last_activity = 0
        self.service.maintenance_once()
        self.assertEqual(self.engine.slept, 0)
        self.service._active = 0
        self.service.maintenance_once()
        self.assertEqual(self.engine.slept, 1)
        self.service.maintenance_once()
        self.assertEqual(self.engine.slept, 1)

    def test_background_thread_stops_cleanly(self):
        service = TriageService(self.engine, self.cache, idle_seconds=0, interval_seconds=0.01)
        self.addCleanup(service.close)
        deadline = time.monotonic() + 4
        while self.engine.slept == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertGreater(self.engine.slept, 0)
        service.close()
        self.assertFalse(service.status()["worker_running"])


if __name__ == "__main__":
    unittest.main()
