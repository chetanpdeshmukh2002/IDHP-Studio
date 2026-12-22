"""Unit tests for PromptSpec extraction, format detection, domain detection, and constraints."""
import unittest
from idhp.spec import (
    OptimizationOptions,
    detect_domain,
    detect_output_format,
    extract_constraints,
    extract_length_spec,
    extract_prompt_spec,
)


class TestPromptSpec(unittest.TestCase):
    def test_format_detection(self):
        self.assertEqual(detect_output_format("Write a welcome email to new subscribers", "writing"), "Email")
        self.assertEqual(detect_output_format("Generate a JSON schema for user profiles", "coding"), "JSON")
        self.assertEqual(detect_output_format("Create a comparison table of PostgreSQL vs MySQL", "analysis"), "Table")
        self.assertEqual(detect_output_format("Give me a step-by-step guide to baking sourdough", "learning"), "Step-by-step")
        self.assertEqual(detect_output_format("Give me 5 bullet points summarizing the report", "summarization"), "Bullet list")
        self.assertEqual(detect_output_format("Write a python function to calculate Fibonacci", "coding"), "Code")

    def test_domain_detection(self):
        self.assertEqual(detect_domain("Build a React Flask web application", "coding"), "Software Engineering")
        self.assertEqual(detect_domain("Calculate ROI on this stock investment portfolio", "analysis"), "Finance & Economics")
        self.assertEqual(detect_domain("Explain diabetes clinical treatment protocols", "analysis"), "Healthcare & Medicine")
        self.assertEqual(detect_domain("Draft a GDPR compliance policy for cookies", "writing"), "Legal & Compliance")

    def test_constraint_extraction(self):
        prompt = "Create a login form. Must use Tailwind CSS. Should include email validation. Avoid using jQuery."
        constraints = extract_constraints(prompt)
        self.assertTrue(any("Must use Tailwind CSS" in c or "must" in c.lower() for c in constraints))
        self.assertTrue(any("avoid" in c.lower() for c in constraints))

    def test_length_extraction(self):
        self.assertEqual(extract_length_spec("Write a 500 words essay on clean energy"), "500 words")
        self.assertEqual(extract_length_spec("Summarize this into 3 bullet points"), "3 bullet points")
        self.assertIn("Concise", extract_length_spec("Give me a concise summary"))

    def test_context_data_separation(self):
        prompt = "Summarize this article.\nContext:\nOpenAI released a new model that improves reasoning."
        spec = extract_prompt_spec(prompt, OptimizationOptions(), detected_intent="summarization")
        self.assertEqual(spec.task, "Summarize this article.")
        self.assertEqual(spec.context_data, "OpenAI released a new model that improves reasoning.")

    def test_user_explicit_options_precedence(self):
        # Even if prompt looks like email, user explicit format 'JSON' must take priority
        opts = OptimizationOptions(output_format="JSON", audience="Executive Team", tone="Persuasive")
        spec = extract_prompt_spec("Write an email update to clients", opts, detected_intent="writing")
        self.assertEqual(spec.output_format, "JSON")
        self.assertEqual(spec.audience, "Executive Team")
        self.assertEqual(spec.tone, "Persuasive")


if __name__ == "__main__":
    unittest.main()
