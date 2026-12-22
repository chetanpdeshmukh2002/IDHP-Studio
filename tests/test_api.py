"""Integration tests for Flask API endpoints."""
import json
import unittest
from app import app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("classifier_available", data)
        self.assertIn("llm_available", data)

    def test_intents_endpoint(self):
        res = self.client.get("/api/intents")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("intents", data)
        self.assertGreaterEqual(len(data["intents"]), 5)

    def test_optimize_valid(self):
        payload = {
            "prompt": "Write a launch email for a sustainable coffee brand.",
            "options": {
                "intent": "writing",
                "audience": "remote workers",
                "tone": "Friendly",
                "output_format": "Email",
            },
        }
        res = self.client.post("/api/optimize", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("optimized_prompt", data)
        self.assertEqual(data["intent"]["id"], "writing")
        self.assertEqual(data["spec"]["format"], "Email")
        self.assertIn("history_id", data)
        self.assertIn("quality_score", data)

    def test_optimize_empty_prompt_returns_400(self):
        res = self.client.post("/api/optimize", json={"prompt": "   "})
        self.assertEqual(res.status_code, 400)
        data = res.get_json()
        self.assertIn("error", data)

    def test_optimize_invalid_payload_returns_400(self):
        res = self.client.post("/api/optimize", data="not a json", content_type="text/plain")
        self.assertEqual(res.status_code, 400)

    def test_optimize_oversized_prompt_returns_400(self):
        oversized = "a" * 15_000
        res = self.client.post("/api/optimize", json={"prompt": oversized})
        self.assertEqual(res.status_code, 400)

    def test_history_endpoints(self):
        # 1. Trigger an optimization to write history
        opt_res = self.client.post(
            "/api/optimize",
            json={"prompt": "Teach me recursion using an analogy."},
        )
        self.assertEqual(opt_res.status_code, 200)
        history_id = opt_res.get_json()["history_id"]
        self.assertIsNotNone(history_id)

        # 2. Get history list
        list_res = self.client.get("/api/history?limit=10")
        self.assertEqual(list_res.status_code, 200)
        items = list_res.get_json()["history"]
        self.assertGreaterEqual(len(items), 1)

        # 3. Post feedback
        fb_res = self.client.post(
            "/api/feedback",
            json={"history_id": history_id, "feedback": "idhp_better", "notes": "Great analogy!"},
        )
        self.assertEqual(fb_res.status_code, 200)

        # 4. Correct intent
        corr_res = self.client.post(
            "/api/history/correct",
            json={"history_id": history_id, "corrected_intent": "learning"},
        )
        self.assertEqual(corr_res.status_code, 200)

        # 5. Delete specific history item
        del_res = self.client.delete(f"/api/history/{history_id}")
        self.assertEqual(del_res.status_code, 200)

    def test_data_quality_endpoint(self):
        res = self.client.get("/api/data/quality")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "clean")

    def test_evaluation_benchmark_endpoint(self):
        res = self.client.post("/api/evaluation/run-benchmark")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("overall_accuracy", data)
        self.assertIn("confusion_matrix", data)


if __name__ == "__main__":
    unittest.main()
