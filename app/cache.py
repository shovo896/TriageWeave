"""Exact-match response caching: RAM, SQLite, and recent historical responses."""

from collections import OrderedDict, Counter
import copy
import hashlib
import json
from pathlib import Path
import threading
import time

from app.database import get_connection


def json_payload(output):
    return json.loads(json.dumps(output, default=lambda value: value.model_dump()))


class ResponseCache:
    def __init__(self, db_path: Path, ttl=3600, stale_ttl=86400,
                 memory_limit=256, disk_limit=2048, clock=time.time):
        if not 0 < ttl <= stale_ttl or memory_limit < 1 or disk_limit < 1:
            raise ValueError("Invalid cache limits")
        self.db_path, self.ttl, self.stale_ttl = db_path, ttl, stale_ttl
        self.memory_limit, self.disk_limit, self.clock = memory_limit, disk_limit, clock
        self._memory, self._counts = OrderedDict(), Counter()
        self._lock = threading.RLock()

    @staticmethod
    def key(ticket, namespace):
        # Preserve case, punctuation and internal whitespace: distinct tickets stay distinct.
        return hashlib.sha256((namespace + "\0" + ticket.strip()).encode()).hexdigest()

    def _remember(self, key, entry):
        self._memory[key] = copy.deepcopy(entry)
        self._memory.move_to_end(key)
        while len(self._memory) > self.memory_limit:
            self._memory.popitem(last=False)

    def _found(self, key, entry, source):
        self._counts[source] += 1
        if source != "history":
            self._remember(key, entry)
        return {**copy.deepcopy(entry), "source": source, "stale": source == "history"}

    def lookup(self, ticket, namespace):
        key, now = self.key(ticket, namespace), self.clock()
        with self._lock:
            entry = self._memory.get(key)
            if entry and 0 <= now - entry["generated_at"] < self.ttl:
                return self._found(key, entry, "memory")
            self._memory.pop(key, None)
            with get_connection(self.db_path) as conn:
                row = conn.execute(
                    "SELECT payload, generated_at FROM response_cache WHERE cache_key = :key AND namespace = :namespace",
                    {"key": key, "namespace": namespace},
                ).fetchone()
                if row and 0 <= now - row["generated_at"] < self.ttl:
                    return self._found(key, {"payload": json.loads(row["payload"]), "generated_at": row["generated_at"]}, "sqlite")
                row = conn.execute(
                    "SELECT payload, generated_at FROM triage_cache_audit "
                    "WHERE cache_key = :key AND namespace = :namespace "
                    "AND generated_at > :oldest AND generated_at <= :now "
                    "ORDER BY generated_at DESC, log_id DESC LIMIT 1",
                    {"key": key, "namespace": namespace, "oldest": now - self.stale_ttl, "now": now},
                ).fetchone()
                if row:
                    return self._found(key, {"payload": json.loads(row["payload"]), "generated_at": row["generated_at"]}, "history")
            self._counts["miss"] += 1
            return None

    def put(self, ticket, namespace, output):
        entry = {"payload": json_payload(output), "generated_at": self.clock()}
        key = self.key(ticket, namespace)
        with self._lock:
            with get_connection(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO response_cache VALUES (:key, :namespace, :payload, :generated)",
                    {"key": key, "namespace": namespace, "payload": json.dumps(entry["payload"]), "generated": entry["generated_at"]},
                )
                conn.execute("DELETE FROM response_cache WHERE generated_at < :oldest", {"oldest": self.clock() - self.stale_ttl})
                conn.execute(
                    "DELETE FROM response_cache WHERE cache_key IN "
                    "(SELECT cache_key FROM response_cache ORDER BY generated_at DESC LIMIT -1 OFFSET :limit)",
                    {"limit": self.disk_limit},
                )
            self._remember(key, entry)
        return entry

    def status(self):
        with self._lock, get_connection(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]
            return dict(layers=["memory", "sqlite", "history"], counters=dict(self._counts),
                        memory_entries=len(self._memory), sqlite_entries=count,
                        ttl_seconds=self.ttl, history_max_age_seconds=self.stale_ttl,
                        memory_limit=self.memory_limit, sqlite_limit=self.disk_limit)
