"""Build a compact coding-intent seed set without loading large CSVs in memory.

The 1.2 GB coding_questions/test.csv is intentionally not read. Its much
smaller train.csv and the Python instruction source provide more than enough
prompt diversity for the initial IDHP intent classifier.
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    (ROOT / "data/raw/coding_questions/train.csv", "question", "coding_questions"),
    (ROOT / "data/raw/python_code_instruction/train.csv", "instruction", "python_code_instruction"),
]
OUT = ROOT / "data/processed/coding_seed.jsonl"
REPORT = ROOT / "data/processed/coding_seed_report.json"
MAX_EXAMPLES = 3_000
MIN_CHARS = 20
MAX_CHARS = 3_500
RANDOM_SEED = 42


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    reservoir, seen, scanned = [], set(), {}
    for path, column, source_name in SOURCES:
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        scanned[source_name] = 0
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            # Some source rows carry extremely long solution fields. We never
            # retain them, but csv must parse the complete row to reach question.
            csv.field_size_limit(sys.maxsize)
            for row in csv.DictReader(handle):
                scanned[source_name] += 1
                text = clean(row.get(column, ""))
                fingerprint = text.casefold()
                if not MIN_CHARS <= len(text) <= MAX_CHARS or fingerprint in seen:
                    continue
                seen.add(fingerprint)
                item = {"text": text, "intent": "coding", "source": source_name}
                # Reservoir sampling keeps a random, fixed-size sample while
                # streaming through the file once.
                if len(reservoir) < MAX_EXAMPLES:
                    reservoir.append(item)
                else:
                    replacement = rng.randrange(len(seen))
                    if replacement < MAX_EXAMPLES:
                        reservoir[replacement] = item
    rng.shuffle(reservoir)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in reservoir), encoding="utf-8")
    report = {"examples_written": len(reservoir), "sources_scanned": scanned, "sources_used": [str(path.relative_to(ROOT)) for path, _, _ in SOURCES], "skipped_large_file": "data/raw/coding_questions/test.csv", "max_examples": MAX_EXAMPLES, "method": "streaming reservoir sample"}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
