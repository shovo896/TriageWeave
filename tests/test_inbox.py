import tempfile
import unittest
from pathlib import Path

from app.database import get_connection, init_db
from app.repository import create_support_ticket, get_support_ticket, list_support_tickets, set_ticket_result


class InboxTests(unittest.TestCase):
    def test_incoming_ticket_is_selected_without_agent_retyping_and_result_stays_linked(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "inbox.db"
            init_db(database)
            with get_connection(database) as conn:
                ticket_id = create_support_ticket(conn, "Customer says: refund my duplicate bill")
            with get_connection(database) as conn:
                ticket = get_support_ticket(conn, ticket_id)
                self.assertEqual(ticket["customer_message"], "Customer says: refund my duplicate bill")
                self.assertIsNone(ticket["latest_log_id"])
                conn.execute("INSERT INTO triage_logs (ticket_text, category, sentiment, urgency, summary, json_valid, latency_ms, tokens_generated, tokens_per_sec, model_variant, model_path) VALUES (:text, 'refund', 'negative', 'high', 'Duplicate charge', 1, 1, 1, 1, 'base', 'test')", {"text": ticket["customer_message"]})
                log_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                set_ticket_result(conn, ticket_id, log_id)
            with get_connection(database) as conn:
                ticket = get_support_ticket(conn, ticket_id)
                self.assertEqual(ticket["latest_log_id"], log_id)
                self.assertEqual(ticket["category"], "refund")
                self.assertEqual(list_support_tickets(conn)[0]["id"], ticket_id)
            init_db(database)
            with get_connection(database) as conn:
                self.assertEqual(len(list_support_tickets(conn)), 1)

    def test_legacy_logs_are_backfilled_once(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "inbox.db"
            init_db(database)
            with get_connection(database) as conn:
                for _ in range(2):
                    conn.execute("INSERT INTO triage_logs (ticket_text, category, sentiment, urgency, summary, json_valid, latency_ms, tokens_generated, tokens_per_sec, model_variant, model_path) VALUES ('My old customer message', 'general', 'neutral', 'low', 'Old ticket', 1, 1, 1, 1, 'base', 'test')")
            init_db(database)
            init_db(database)
            with get_connection(database) as conn:
                tickets = list_support_tickets(conn)
                self.assertEqual(len(tickets), 1)
                self.assertEqual(tickets[0]["source"], "legacy")
                self.assertEqual(tickets[0]["latest_log_id"], 2)


if __name__ == "__main__":
    unittest.main()
