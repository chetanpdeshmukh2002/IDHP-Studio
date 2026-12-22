"""Unit tests for Research Evaluation, Benchmark Loader, and Data Quality Auditor."""
import unittest
from idhp.data_quality import DataQualityAuditor
from idhp.evaluation import BenchmarkItem, ResearchEvaluator
from idhp.routing import HybridRouter


class TestEvaluationAndDataQuality(unittest.TestCase):
    def test_benchmark_loader_and_evaluation(self):
        evaluator = ResearchEvaluator()
        items = evaluator.load_benchmark()
        self.assertGreaterEqual(len(items), 30)

        # Verify benchmark sample schema
        sample = items[0]
        self.assertIsInstance(sample.id, str)
        self.assertIsInstance(sample.prompt, str)
        self.assertIsInstance(sample.expected_intent, str)
        self.assertIsInstance(sample.expected_constraints, list)

        # Evaluate routing
        router = HybridRouter()
        routing_eval = evaluator.evaluate_routing(router, items=items)
        self.assertIn("overall_accuracy", routing_eval)
        self.assertIn("confusion_matrix", routing_eval)
        self.assertIn("class_metrics", routing_eval)
        self.assertIn("macro_avg", routing_eval)

    def test_ablation_study_modes(self):
        evaluator = ResearchEvaluator()
        router = HybridRouter()
        items = evaluator.load_benchmark()[:10]  # quick subset
        ablation = evaluator.run_ablation_study(router, items=items)

        self.assertIn("ablation_results", ablation)
        results = ablation["ablation_results"]
        self.assertIn("rules_only", results)
        self.assertIn("ml_only", results)
        self.assertIn("generic_template", results)
        self.assertIn("ml_plus_rules", results)
        self.assertIn("full_idhp", results)

        # Generic template should score significantly lower on quality checks than full IDHP
        self.assertLess(results["generic_template"]["checks_pass_rate"], results["full_idhp"]["checks_pass_rate"])

    def test_data_quality_leakage_audit(self):
        auditor = DataQualityAuditor()
        audit_res = auditor.audit()

        self.assertIn("status", audit_res)
        self.assertIn("leakage_audit", audit_res)
        self.assertEqual(audit_res["leakage_audit"]["train_val_overlap"], 0)
        self.assertEqual(audit_res["leakage_audit"]["train_test_overlap"], 0)
        self.assertEqual(audit_res["leakage_audit"]["val_test_overlap"], 0)
        self.assertFalse(audit_res["has_leakage"])


if __name__ == "__main__":
    unittest.main()
