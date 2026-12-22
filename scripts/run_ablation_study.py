"""Executes reproducible ablation experiments comparing IDHP configurations against baselines."""
import json
import sys
from pathlib import Path

# Ensure root is in path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from idhp.engine import IDHPEngine


def main():
    engine = IDHPEngine()
    evaluator = engine.evaluator
    router = engine.router
    llm = engine.llm

    print("\n" + "=" * 70)
    print("                 IDHP RESEARCH ABLATION STUDY                 ")
    print("=" * 70)
    print(f"Benchmark Dataset:  {evaluator.benchmark_path.relative_to(ROOT)}")
    print(f"Classifier Status:  {'LOADED' if router.classifier_available else 'RULES ONLY'}")
    print(f"LLM Status:         {'AVAILABLE' if llm.is_available else 'OFFLINE (Opt-in)'}")
    print("-" * 70)

    # 1. Routing Evaluation
    routing_eval = evaluator.evaluate_routing(router)
    print("Intent Routing Evaluation:")
    print(f"  • Overall Routing Accuracy : {routing_eval.get('overall_accuracy', 0)*100:.2f}%")
    print(f"  • Rule-only Accuracy       : {routing_eval.get('rule_accuracy', 0)*100:.2f}%")
    if routing_eval.get("ml_accuracy") is not None:
        print(f"  • ML-only Accuracy         : {routing_eval.get('ml_accuracy', 0)*100:.2f}%")
    print(f"  • Rule-ML Agreement Rate   : {routing_eval.get('rule_ml_agreement_rate', 0)*100:.2f}%")
    print(f"  • Conflict Rate            : {routing_eval.get('conflict_rate', 0)*100:.2f}%")
    print(f"  • Macro F1-Score           : {routing_eval.get('macro_avg', {}).get('f1_score', 0):.4f}")

    print("\nConfidence Calibration:")
    for tier, cal in routing_eval.get("confidence_calibration", {}).items():
        print(f"  • {tier.upper():6} confidence ({cal['count']:2d} samples): {cal['accuracy']*100:5.1f}% accuracy")

    # 2. Ablation Studies
    print("\n" + "-" * 70)
    print("Ablation Configurations Matrix:")
    ablation_res = evaluator.run_ablation_study(router, llm_client=llm)

    print(f"{'Mode':<32} | {'Intent Acc':<12} | {'Avg Quality':<12} | {'Checks Pass':<12}")
    print("-" * 70)
    for mode_k, data in ablation_res.get("ablation_results", {}).items():
        name = data["name"]
        acc = f"{data['intent_accuracy']*100:.1f}%"
        q_score = f"{data['avg_quality_score']:.1f}%"
        pass_rate = f"{data['checks_pass_rate']:.1f}%"
        print(f"{name:<32} | {acc:<12} | {q_score:<12} | {pass_rate:<12}")

    # Save to disk
    full_report = {
        "routing_evaluation": routing_eval,
        "ablation_study": ablation_res,
    }
    out_file = ROOT / "data" / "processed" / "ablation_results.json"
    out_file.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("=" * 70)
    print(f"Saved full evaluation report to: {out_file.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
