"""Dataset Quality, Provenance, and Data Leakage Audit utilities."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


class DataQualityAuditor:
    """Audits train/val/test splits for leakage, class balance, and text statistics."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.root = Path(__file__).resolve().parents[1]
        self.data_dir = data_dir or (self.root / "data" / "processed")

    def _read_jsonl(self, filename: str) -> List[Dict[str, Any]]:
        path = self.data_dir / filename
        if not path.exists():
            return []
        items = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        items.append(json.loads(line))
                    except Exception:
                        pass
        return items

    def audit(self) -> Dict[str, Any]:
        """
        Runs comprehensive data quality checks on the processed IDHP dataset.
        """
        splits = {
            "train": self._read_jsonl("idhp_train.jsonl"),
            "val": self._read_jsonl("idhp_val.jsonl"),
            "test": self._read_jsonl("idhp_test.jsonl"),
        }

        total_samples = sum(len(v) for v in splits.values())
        if total_samples == 0:
            return {"error": "Processed datasets not found in data/processed/."}

        # 1. Leakage Analysis (Cross-Split Duplicates)
        split_fingerprints: Dict[str, Set[str]] = {
            s: {row.get("text", "").strip().casefold() for row in rows}
            for s, rows in splits.items()
        }

        leakage = {
            "train_val_overlap": len(split_fingerprints["train"] & split_fingerprints["val"]),
            "train_test_overlap": len(split_fingerprints["train"] & split_fingerprints["test"]),
            "val_test_overlap": len(split_fingerprints["val"] & split_fingerprints["test"]),
        }
        has_leakage = any(v > 0 for v in leakage.values())

        # 2. Class Distribution
        class_counts: Dict[str, Dict[str, int]] = {}
        for split_name, rows in splits.items():
            class_counts[split_name] = dict(Counter(r.get("intent", "unknown") for r in rows))

        # 3. Source Provenance
        all_sources = Counter()
        for rows in splits.values():
            for r in rows:
                all_sources[r.get("source", "unknown")] += 1

        # 4. Text Length Statistics
        lengths_by_intent: Dict[str, List[int]] = defaultdict(list)
        for rows in splits.values():
            for r in rows:
                text = r.get("text", "")
                lengths_by_intent[r.get("intent", "unknown")].append(len(text))

        length_stats = {}
        for intent, lengths in lengths_by_intent.items():
            if lengths:
                sorted_l = sorted(lengths)
                length_stats[intent] = {
                    "count": len(lengths),
                    "min_chars": min(lengths),
                    "max_chars": max(lengths),
                    "mean_chars": round(sum(lengths) / len(lengths), 1),
                    "median_chars": sorted_l[len(sorted_l) // 2],
                }

        return {
            "status": "clean" if not has_leakage else "warning",
            "total_samples": total_samples,
            "splits": {k: len(v) for k, v in splits.items()},
            "leakage_audit": leakage,
            "has_leakage": has_leakage,
            "class_distribution": class_counts,
            "source_provenance": dict(all_sources),
            "text_length_statistics": length_stats,
            "verdict": "Zero duplicate leakage detected across train, validation, and test splits." if not has_leakage else "Leakage detected between splits.",
        }
