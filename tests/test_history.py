"""Unit tests for SQLite HistoryStore operations."""
import gc
import tempfile
import unittest
from pathlib import Path
from idhp.history import HistoryStore


class TestHistoryStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_history.db"
        self.store = HistoryStore(db_path=self.db_path)

    def tearDown(self):
        del self.store
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_save_and_retrieve(self):
        record_id = self.store.save(
            original_prompt="Write a Python script",
            optimized_prompt="## Role\nExpert\n## Task\n<user_task>Write a Python script</user_task>",
            intent="coding",
            spec={"task": "Write a Python script", "audience": "General audience"},
            confidence=0.95,
            routing_source="hybrid agreement",
            has_conflict=False,
            mode="deterministic IDHP",
        )
        self.assertIsInstance(record_id, int)

        record = self.store.get_by_id(record_id)
        self.assertIsNotNone(record)
        self.assertEqual(record["intent"], "coding")
        self.assertEqual(record["original_prompt"], "Write a Python script")
        self.assertEqual(record["confidence"], 0.95)
        self.assertEqual(record["spec"]["task"], "Write a Python script")

    def test_update_answer_and_feedback(self):
        record_id = self.store.save(
            original_prompt="Summarize text",
            optimized_prompt="Blueprint text",
            intent="summarization",
        )
        updated = self.store.update_answer(
            record_id=record_id,
            generated_answer="This is the generated summary.",
            original_answer="Original prompt summary.",
            model_name="gemini-2.5-flash",
        )
        self.assertTrue(updated)

        feedback_updated = self.store.update_feedback(record_id, "idhp_better", notes="Much more structured")
        self.assertTrue(feedback_updated)

        record = self.store.get_by_id(record_id)
        self.assertEqual(record["generated_answer"], "This is the generated summary.")
        self.assertEqual(record["original_answer"], "Original prompt summary.")
        self.assertEqual(record["feedback"], "idhp_better")
        self.assertEqual(record["feedback_notes"], "Much more structured")

    def test_correct_intent(self):
        record_id = self.store.save(
            original_prompt="Analyze code performance",
            optimized_prompt="Blueprint",
            intent="coding",
        )
        corrected = self.store.correct_intent(record_id, "analysis")
        self.assertTrue(corrected)

        record = self.store.get_by_id(record_id)
        self.assertEqual(record["corrected_intent"], "analysis")

    def test_list_and_delete(self):
        for i in range(5):
            self.store.save(
                original_prompt=f"Prompt #{i}",
                optimized_prompt=f"Blueprint #{i}",
                intent="coding" if i % 2 == 0 else "writing",
            )

        items = self.store.list_recent(limit=10)
        self.assertEqual(len(items), 5)

        # Delete one
        self.assertTrue(self.store.delete_by_id(items[0]["id"]))
        self.assertEqual(len(self.store.list_recent()), 4)

        # Clear all
        cleared_count = self.store.clear_all()
        self.assertEqual(cleared_count, 4)
        self.assertEqual(len(self.store.list_recent()), 0)


if __name__ == "__main__":
    unittest.main()
