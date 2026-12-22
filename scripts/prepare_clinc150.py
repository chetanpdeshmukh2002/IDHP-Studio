"""Create a balanced, traceable IDHP seed set from CLINC150.

CLINC150's labels do not match IDHP exactly. This script maps only clearly
compatible classes, preserves the original label, and reports missing IDHP
classes rather than inventing labels. Run from the repository root:
    python scripts/prepare_clinc150.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "clinc150" / "data_full.json"
OUT_DIR = ROOT / "data" / "processed"

# Conservative mapping: these utterances are useful as seed examples, but this
# does not claim that CLINC provides a complete prompt-optimization taxonomy.
LABEL_MAP = {
    "writing": {"translate", "text", "spelling", "change_language", "change_accent"},
    "learning": {"definition", "calculator", "measurement_conversion"},
}
MAPPED_LABELS = {source: target for target, sources in LABEL_MAP.items() for source in sources}
IDHP_LABELS = ("coding", "writing", "analysis", "summarization", "learning", "general")
RANDOM_SEED = 42


def target_label(source_label: str) -> str:
    """Keep target labels conservative; all remaining assistant intents are general."""
    return MAPPED_LABELS.get(source_label, "general")


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Missing {SOURCE}. Extract CLINC150 into data/raw/clinc150 first.")
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"source": str(SOURCE.relative_to(ROOT)), "random_seed": RANDOM_SEED, "splits": {}, "warning": "CLINC150 supplies no direct coding, analysis, or summarization examples. Keep the rule router for those labels until IDHP-specific data is collected."}
    rng = random.Random(RANDOM_SEED)

    for split in ("train", "val", "test"):
        grouped = defaultdict(list)
        for text, source_intent in raw[split]:
            label = target_label(source_intent)
            grouped[label].append({"text": text, "intent": label, "source_intent": source_intent, "source": "CLINC150", "split": split})
        # Do not let CLINC's many banking/device labels dominate the two smaller
        # compatible groups.  Keep a balanced seed set for inspection/training.
        cap = min(len(rows) for rows in grouped.values())
        selected = []
        for label, rows in sorted(grouped.items()):
            rng.shuffle(rows)
            selected.extend(rows[:cap])
        rng.shuffle(selected)
        target = OUT_DIR / f"clinc150_idhp_{split}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
        report["splits"][split] = {"rows": len(selected), "per_idhp_label": dict(sorted(Counter(row["intent"] for row in selected).items())), "file": str(target.relative_to(ROOT))}

    report["missing_idhp_labels"] = [label for label in IDHP_LABELS if label not in {"writing", "learning", "general"}]
    (OUT_DIR / "clinc150_idhp_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
