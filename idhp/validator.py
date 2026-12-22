"""Structural and quality validation for optimized prompt blueprints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
from idhp.spec import PromptSpec


@dataclass
class QualityCheck:
    id: str
    label: str
    description: str
    passed: bool
    category: str  # "structural", "safety", "intent_fidelity"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "passed": self.passed,
            "category": self.category,
        }


class PromptValidator:
    """Validates structural completeness and safety properties of generated prompt blueprints."""

    @staticmethod
    def validate(optimized_prompt: str, spec: PromptSpec, intent: str) -> List[QualityCheck]:
        checks = []

        # 1. Structural Checks
        role_present = "## Role" in optimized_prompt
        checks.append(QualityCheck(
            id="role_definition",
            label="Expert Role Defined",
            description="Prompt establishes an authoritative persona and clear objective.",
            passed=role_present,
            category="structural",
        ))

        task_delimited = "<user_task>" in optimized_prompt and "</user_task>" in optimized_prompt
        task_content_ok = spec.task.strip() in optimized_prompt
        checks.append(QualityCheck(
            id="task_isolation",
            label="Concrete Task Delimitation",
            description="User task is cleanly isolated within structured XML tags.",
            passed=task_delimited and task_content_ok,
            category="structural",
        ))

        format_present = any(kw in optimized_prompt for kw in ["Output Format:", "Deliverable Format:", "Summary Format:", "Lesson Format:"])
        checks.append(QualityCheck(
            id="format_specification",
            label="Explicit Deliverable Format",
            description="Output format is concretely declared to guide downstream generation.",
            passed=format_present,
            category="structural",
        ))

        audience_present = any(kw in optimized_prompt for kw in ["Target Audience", "Learner Level", "Write for:"]) and spec.audience in optimized_prompt
        checks.append(QualityCheck(
            id="audience_alignment",
            label="Audience Context Specified",
            description="Target audience and proficiency level are explicitly communicated.",
            passed=audience_present,
            category="structural",
        ))

        constraints_present = any(kw in optimized_prompt for kw in ["Constraints:", "Constraints & Boundaries:", "Style & Content Constraints:"])
        checks.append(QualityCheck(
            id="constraints_preservation",
            label="Negative & Positive Constraints",
            description="Explicit user constraints and behavioral guardrails are preserved.",
            passed=constraints_present,
            category="structural",
        ))

        # 2. Safety & Prompt Injection Check
        safety_present = "SAFETY DIRECTIVE" in optimized_prompt or "CRITICAL DIRECTIVE" in optimized_prompt
        checks.append(QualityCheck(
            id="injection_guard",
            label="Prompt Injection Isolation",
            description="Prompt contains defensive instructions to treat input text strictly as data.",
            passed=safety_present,
            category="safety",
        ))

        # 3. Intent-Specific Fidelity Check
        intent_markers = {
            "coding": ["Complete Implementation", "Error Handling", "Engineering Standards"],
            "writing": ["Editorial Directives", "Hook & Structure", "Voice"],
            "analysis": ["Separation of Facts vs Assumptions", "Analytical Rigor", "Evidence-Based"],
            "summarization": ["Strict Fidelity", "Zero External Hallucinations", "Distillation Specifications"],
            "learning": ["Intuitive Mental Model", "Teaching Framework", "Common Misconceptions"],
            "general": ["Quality Standards", "Self-Contained Deliverable"],
        }
        required_markers = intent_markers.get(intent, ["Quality Bar"])
        intent_passed = any(m in optimized_prompt for m in required_markers)
        checks.append(QualityCheck(
            id="intent_fidelity",
            label="Intent-Specific Blueprint Depth",
            description=f"Blueprint includes specialized directives tailored for '{intent}'.",
            passed=intent_passed,
            category="intent_fidelity",
        ))

        return checks

    @staticmethod
    def calculate_score(checks: List[QualityCheck]) -> float:
        if not checks:
            return 0.0
        passed_count = sum(1 for c in checks if c.passed)
        return round((passed_count / len(checks)) * 100, 1)
