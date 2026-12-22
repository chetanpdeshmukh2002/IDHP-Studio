"""Research evaluation suite: classifier benchmarks, routing metrics, and ablation studies."""
from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from idhp.blueprints import build_optimized_prompt
from idhp.routing import HybridRouter
from idhp.spec import INTENTS, OptimizationOptions, extract_prompt_spec
from idhp.validator import PromptValidator


@dataclass
class BenchmarkItem:
    id: str
    prompt: str
    expected_intent: str
    domain: str
    expected_constraints: List[str]
    split: str = "test"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkItem":
        constraints = data.get("expected_constraints", [])
        if isinstance(constraints, str):
            constraints = [c.strip() for c in constraints.split(";") if c.strip()]
        return cls(
            id=str(data.get("id", "")),
            prompt=str(data.get("prompt", "")),
            expected_intent=str(data.get("expected_intent", "general")),
            domain=str(data.get("domain", "General Knowledge")),
            expected_constraints=constraints,
            split=str(data.get("split", "test")),
        )


class ResearchEvaluator:
    """Provides reproducible benchmarks, routing audits, and ablation experiments."""

    def __init__(self, benchmark_path: Optional[Path] = None):
        self.root = Path(__file__).resolve().parents[1]
        self.benchmark_path = benchmark_path or (self.root / "data" / "benchmark" / "idhp_benchmark_v1.jsonl")

    def load_benchmark(self) -> List[BenchmarkItem]:
        """Loads curated benchmark items from JSONL."""
        if not self.benchmark_path.exists():
            return []
        items = []
        with self.benchmark_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(BenchmarkItem.from_dict(json.loads(line)))
        return items

    def evaluate_routing(self, router: HybridRouter, items: Optional[List[BenchmarkItem]] = None) -> Dict[str, Any]:
        """
        Empirically evaluates intent detection across Rules, ML, and Hybrid arbitration.
        """
        dataset = items if items is not None else self.load_benchmark()
        if not dataset:
            return {"error": "Benchmark dataset is empty or not found."}

        total = len(dataset)
        hybrid_correct = 0
        rule_correct = 0
        ml_correct = 0
        agreements = 0
        conflicts = 0

        tier_counts = {"high": 0, "medium": 0, "low": 0}
        tier_correct = {"high": 0, "medium": 0, "low": 0}

        y_true = []
        y_pred_hybrid = []

        per_intent_stats = defaultdict(lambda: {"total": 0, "correct": 0, "predicted": 0})

        for item in dataset:
            y_true.append(item.expected_intent)
            per_intent_stats[item.expected_intent]["total"] += 1

            # Run hybrid router
            res = router.route(item.prompt, forced_intent="auto")
            y_pred_hybrid.append(res.intent)
            per_intent_stats[res.intent]["predicted"] += 1

            if res.intent == item.expected_intent:
                hybrid_correct += 1
                per_intent_stats[item.expected_intent]["correct"] += 1

            # Rule match
            rule_win, _ = router.evaluate_rules(item.prompt)
            if rule_win == item.expected_intent:
                rule_correct += 1

            # ML match
            if res.ml_winner == item.expected_intent:
                ml_correct += 1

            if rule_win == res.ml_winner:
                agreements += 1
            if res.has_conflict:
                conflicts += 1

            tier = res.confidence_tier
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            if res.intent == item.expected_intent:
                tier_correct[tier] = tier_correct.get(tier, 0) + 1

        labels = sorted(INTENTS.keys())
        matrix = [[0] * len(labels) for _ in range(len(labels))]
        label_to_idx = {l: i for i, l in enumerate(labels)}

        for true_l, pred_l in zip(y_true, y_pred_hybrid):
            if true_l in label_to_idx and pred_l in label_to_idx:
                matrix[label_to_idx[true_l]][label_to_idx[pred_l]] += 1

        # Calculate per-class Precision, Recall, F1
        class_metrics = {}
        for l in labels:
            stats = per_intent_stats[l]
            tp = stats["correct"]
            total_actual = stats["total"]
            total_pred = stats["predicted"]

            precision = (tp / total_pred) if total_pred > 0 else 0.0
            recall = (tp / total_actual) if total_actual > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            class_metrics[l] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "support": total_actual,
            }

        macro_precision = sum(m["precision"] for m in class_metrics.values()) / len(labels)
        macro_recall = sum(m["recall"] for m in class_metrics.values()) / len(labels)
        macro_f1 = sum(m["f1_score"] for m in class_metrics.values()) / len(labels)

        calibration = {}
        for tier in ("high", "medium", "low"):
            count = tier_counts.get(tier, 0)
            corr = tier_correct.get(tier, 0)
            calibration[tier] = {
                "count": count,
                "accuracy": round(corr / count, 4) if count > 0 else 0.0,
            }

        return {
            "total_samples": total,
            "overall_accuracy": round(hybrid_correct / total, 4),
            "rule_accuracy": round(rule_correct / total, 4),
            "ml_accuracy": round(ml_correct / total, 4) if router.classifier_available else None,
            "rule_ml_agreement_rate": round(agreements / total, 4),
            "conflict_rate": round(conflicts / total, 4),
            "macro_avg": {
                "precision": round(macro_precision, 4),
                "recall": round(macro_recall, 4),
                "f1_score": round(macro_f1, 4),
            },
            "class_metrics": class_metrics,
            "confidence_calibration": calibration,
            "confusion_matrix": matrix,
            "labels": labels,
        }

    def run_ablation_study(
        self,
        router: HybridRouter,
        items: Optional[List[BenchmarkItem]] = None,
        llm_client: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Executes the 6 defined ablation modes and calculates structural & routing metrics.
        
        Modes:
        1. rules_only: Keyword rules only + IDHP Blueprints
        2. ml_only: ML classifier only + IDHP Blueprints
        3. generic_template: Hybrid routing + Generic template
        4. ml_plus_rules: Hybrid routing + IDHP Blueprints
        5. full_idhp: Hybrid routing + PromptSpec + Intent Blueprints + Validation
        6. full_idhp_plus_llm: Full IDHP + LLM refinement (if LLM is available)
        """
        dataset = items if items is not None else self.load_benchmark()
        if not dataset:
            return {"error": "Benchmark dataset is empty or not found."}

        results = {}

        def generic_builder(spec):
            return f"Act as an assistant. Fulfill the following task:\n<user_task>\n{spec.task}\n</user_task>\nFormat: {spec.output_format}\nAudience: {spec.audience}\nDeliver clear response."

        modes = [
            ("rules_only", "Rules Only (No ML)"),
            ("ml_only", "ML Only (No Rules)"),
            ("generic_template", "Generic Template Baseline"),
            ("ml_plus_rules", "ML + Rules Hybrid"),
            ("full_idhp", "Full IDHP (Deterministic)"),
        ]

        if llm_client and llm_client.is_available:
            modes.append(("full_idhp_plus_llm", "Full IDHP + LLM Refinement"))

        for mode_key, mode_title in modes:
            correct_intents = 0
            total_quality_score = 0.0
            total_checks_passed = 0
            total_checks_count = 0

            for item in dataset:
                # 1. Determine intent based on ablation mode
                if mode_key == "rules_only":
                    intent, _ = router.evaluate_rules(item.prompt)
                elif mode_key == "ml_only":
                    r = router.route(item.prompt)
                    intent = r.ml_winner or "general"
                else:
                    r = router.route(item.prompt)
                    intent = r.intent

                if intent == item.expected_intent:
                    correct_intents += 1

                # 2. Extract specification
                spec = extract_prompt_spec(item.prompt, OptimizationOptions(), detected_intent=intent)

                # 3. Build prompt
                if mode_key == "generic_template":
                    prompt_text = generic_builder(spec)
                else:
                    prompt_text = build_optimized_prompt(spec, intent)

                if mode_key == "full_idhp_plus_llm" and llm_client:
                    try:
                        prompt_text = llm_client.refine_prompt(prompt_text)
                    except Exception:
                        pass

                # 4. Validate
                checks = PromptValidator.validate(prompt_text, spec, intent)
                score = PromptValidator.calculate_score(checks)
                total_quality_score += score
                total_checks_passed += sum(1 for c in checks if c.passed)
                total_checks_count += len(checks)

            total_items = len(dataset)
            results[mode_key] = {
                "name": mode_title,
                "intent_accuracy": round(correct_intents / total_items, 4),
                "avg_quality_score": round(total_quality_score / total_items, 2),
                "checks_pass_rate": round((total_checks_passed / total_checks_count) * 100, 2) if total_checks_count else 0.0,
            }

        return {
            "total_benchmark_samples": len(dataset),
            "ablation_results": results,
        }

    def export_csv(self, routing_metrics: Dict[str, Any]) -> str:
        """Exports class metrics as CSV string."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Intent", "Precision", "Recall", "F1-Score", "Support"])
        for intent, m in routing_metrics.get("class_metrics", {}).items():
            writer.writerow([intent, m["precision"], m["recall"], m["f1_score"], m["support"]])
        macro = routing_metrics.get("macro_avg", {})
        writer.writerow(["macro_avg", macro.get("precision"), macro.get("recall"), macro.get("f1_score"), routing_metrics.get("total_samples")])
        return output.getvalue()
