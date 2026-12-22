"""Unit tests for Hybrid Intent Routing, Confidence Tiers, and Conflict Arbitration."""
import unittest
from idhp.routing import HybridRouter


class TestHybridRouting(unittest.TestCase):
    def setUp(self):
        self.router = HybridRouter()

    def test_rule_evaluation_coding(self):
        rule_winner, scores = self.router.evaluate_rules("Write a python script with a SQL database")
        self.assertEqual(rule_winner, "coding")
        self.assertGreater(scores["coding"], 0)

    def test_rule_evaluation_writing(self):
        rule_winner, scores = self.router.evaluate_rules("Write a creative story and draft a newsletter email")
        self.assertEqual(rule_winner, "writing")
        self.assertGreater(scores["writing"], 0)

    def test_rule_evaluation_summarization(self):
        rule_winner, scores = self.router.evaluate_rules("Summarize this article and give me the tldr key points")
        self.assertEqual(rule_winner, "summarization")
        self.assertGreater(scores["summarization"], 0)

    def test_forced_intent_override(self):
        res = self.router.route("Write a python script", forced_intent="analysis")
        self.assertEqual(res.intent, "analysis")
        self.assertEqual(res.routing_source, "manual selection")
        self.assertEqual(res.confidence, 1.0)
        self.assertEqual(res.confidence_tier, "high")
        self.assertFalse(res.requires_confirmation)

    def test_confidence_tiers(self):
        # Coding prompt with high confidence
        res = self.router.route("Write a complete Python function with unit tests and Dockerfile.")
        self.assertEqual(res.intent, "coding")
        self.assertIn(res.confidence_tier, ("high", "medium"))
        self.assertIn(res.routing_source, ("hybrid agreement", "trained classifier", "rule fallback"))

    def test_conflict_flag_structure(self):
        res = self.router.route("Analyze why Python is popular for data analysis vs JavaScript.")
        self.assertIsInstance(res.has_conflict, bool)
        self.assertIsInstance(res.top_suggestions, list)
        self.assertGreaterEqual(len(res.top_suggestions), 1)


if __name__ == "__main__":
    unittest.main()
