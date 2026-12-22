"""Unit tests for Intent Blueprints and Structural Validator."""
import unittest
from idhp.blueprints import build_optimized_prompt
from idhp.spec import OptimizationOptions, extract_prompt_spec
from idhp.validator import PromptValidator


class TestBlueprintsAndValidation(unittest.TestCase):
    def test_all_six_intent_blueprints(self):
        intents = ["coding", "writing", "analysis", "summarization", "learning", "general"]
        for intent in intents:
            prompt = f"Perform a high quality task for {intent}."
            spec = extract_prompt_spec(prompt, OptimizationOptions(), detected_intent=intent)
            blueprint = build_optimized_prompt(spec, intent)

            # Essential structural assertions
            self.assertIn("## Role", blueprint)
            self.assertIn("<user_task>", blueprint)
            self.assertIn("</user_task>", blueprint)
            self.assertIn("SAFETY DIRECTIVE", blueprint)
            self.assertIn("## Quality Bar", blueprint)

            # Validation checklist
            checks = PromptValidator.validate(blueprint, spec, intent)
            score = PromptValidator.calculate_score(checks)
            self.assertEqual(score, 100.0, f"Blueprint for intent '{intent}' failed validation: {checks}")

    def test_coding_blueprint_specifics(self):
        spec = extract_prompt_spec("Build a Python REST API", OptimizationOptions(), detected_intent="coding")
        blueprint = build_optimized_prompt(spec, "coding")
        self.assertIn("Complete Implementation", blueprint)
        self.assertIn("Error Handling & Resilience", blueprint)
        self.assertIn("Dependencies & Setup", blueprint)

    def test_analysis_blueprint_specifics(self):
        spec = extract_prompt_spec("Compare AWS vs GCP", OptimizationOptions(), detected_intent="analysis")
        blueprint = build_optimized_prompt(spec, "analysis")
        self.assertIn("Separation of Facts vs Assumptions", blueprint)
        self.assertIn("Structured Evaluation", blueprint)
        self.assertIn("Uncertainty & Risk", blueprint)

    def test_summarization_blueprint_specifics(self):
        spec = extract_prompt_spec("Summarize this doc", OptimizationOptions(), detected_intent="summarization")
        blueprint = build_optimized_prompt(spec, "summarization")
        self.assertIn("Zero External Hallucinations", blueprint)
        self.assertIn("Preservation of Critical Nuance", blueprint)

    def test_learning_blueprint_specifics(self):
        spec = extract_prompt_spec("Teach me calculus", OptimizationOptions(), detected_intent="learning")
        blueprint = build_optimized_prompt(spec, "learning")
        self.assertIn("Intuitive Mental Model", blueprint)
        self.assertIn("Concrete Worked Example", blueprint)
        self.assertIn("Common Misconceptions", blueprint)
        self.assertIn("Quick Check for Understanding", blueprint)


if __name__ == "__main__":
    unittest.main()
