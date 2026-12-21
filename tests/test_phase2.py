import tempfile
import unittest
import tempfile
from pathlib import Path
import numpy as np

from chat import auto_title
from database import Database
from rag import chunk_pages
from rag import rewrite_query
from memory import trim_history
from model import _filtered_distribution
import torch
from vector_store import VectorStore


class TestPhase2(unittest.TestCase):
    def test_chunking_overlap(self):
        chunks = chunk_pages([{"text": "a" * 2400, "page": 1, "section": 1}],
                             chunk_chars=1000, overlap_chars=100)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(chunk["text"] for chunk in chunks))

    def test_database_crud(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            database = Database(Path(directory) / "test.sqlite3")
            database.upsert_chat("c1", "Test", "system", {}, "2026-01-01", "2026-01-01")
            database.add_message("c1", "user", "hello", "2026-01-01")
            self.assertEqual(database.get_messages("c1")[0]["content"], "hello")
            database.delete_chat("c1")
            self.assertIsNone(database.get_chat("c1"))

    def test_auto_title(self):
        self.assertEqual(auto_title("Machine Learning"), "Machine Learning")
        self.assertLessEqual(len(auto_title(" ".join(["word"] * 20))), 52)

    def test_chunk_page_metadata(self):
        chunks = chunk_pages([{"text": "Page facts " * 100, "page": 3, "section": 3}],
                             chunk_chars=120, overlap_chars=20)
        self.assertTrue(chunks)
        self.assertTrue(all(chunk["page"] == 3 for chunk in chunks))

    def test_query_rewriting(self):
        rewritten = rewrite_query("What about its types?", [
            {"role": "user", "content": "What is Machine Learning?"},
        ])
        self.assertIn("Machine Learning", rewritten)

    def test_context_trimming(self):
        class TinyTokenizer:
            def encode(self, text, add_special_tokens=False):
                return text.split()
        history = [
            {"role": "user", "content": "one " * 20},
            {"role": "assistant", "content": "two " * 20},
            {"role": "user", "content": "latest"},
        ]
        trimmed = trim_history(history, TinyTokenizer(), token_budget=30, reserve_tokens=10)
        self.assertIn(history[-1], trimmed)

    def test_sampling_temperature_zero(self):
        probabilities = _filtered_distribution(torch.tensor([1.0, 3.0, 2.0]),
                                               temperature=0, top_k=0, top_p=1)
        self.assertEqual(probabilities.argmax().item(), 1)
        self.assertEqual(probabilities.sum().item(), 1.0)

    def test_top_p_keeps_best(self):
        probabilities = _filtered_distribution(torch.tensor([10.0, 9.0, 8.0]),
                                               temperature=1, top_k=0, top_p=0.01)
        self.assertGreater(probabilities[0].item(), 0)

    def test_retrieval_ranking(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            store = VectorStore(Path(directory))
            store.add(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                      [{"document": "a", "text": "A"},
                       {"document": "b", "text": "B"}])
            results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)
            self.assertEqual(results[0]["document"], "a")

    def test_edit_branch_truncates_later_messages(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            database = Database(Path(directory) / "edit.sqlite3")
            database.upsert_chat("c1", "Edit", "system", {}, "2026-01-01", "2026-01-01")
            first = database.add_message("c1", "user", "first", "2026-01-01")
            database.add_message("c1", "assistant", "answer 1", "2026-01-01")
            database.add_message("c1", "user", "second", "2026-01-01")
            database.add_message("c1", "assistant", "answer 2", "2026-01-01")
            database.edit_branch("c1", first, "edited first")
            messages = database.get_messages("c1")
            self.assertEqual([message["content"] for message in messages],
                             ["edited first"])


if __name__ == "__main__":
    unittest.main()
