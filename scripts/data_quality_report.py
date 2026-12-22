"""Runs a comprehensive dataset quality and duplicate leakage audit for IDHP datasets."""
import json
import sys
from pathlib import Path

# Ensure root is in path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from idhp.data_quality import DataQualityAuditor


def main():
    auditor = DataQualityAuditor()
    report = auditor.audit()

    out_file = ROOT / "data" / "processed" / "data_quality_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("           IDHP DATASET QUALITY & LEAKAGE AUDIT           ")
    print("=" * 60)
    print(f"Status:             {report.get('status', 'unknown').upper()}")
    print(f"Total Samples:      {report.get('total_samples', 0):,}")
    print(f"Splits:             {report.get('splits', {})}")
    print(f"Verdict:            {report.get('verdict', '')}")
    print("-" * 60)
    print("Leakage Audit (Cross-Split Duplicate Overlaps):")
    for k, v in report.get("leakage_audit", {}).items():
        print(f"  • {k:22}: {v} duplicate pairs")
    print("-" * 60)
    print("Class Distribution per Split:")
    for split_name, counts in report.get("class_distribution", {}).items():
        print(f"  [{split_name.upper()}] (total={sum(counts.values()):,}):")
        for cls_name, c in sorted(counts.items()):
            print(f"    - {cls_name:15}: {c:5d} ({c/sum(counts.values())*100:5.1f}%)")
    print("-" * 60)
    print("Source Provenance:")
    for src, c in sorted(report.get("source_provenance", {}).items()):
        print(f"  • {src:25}: {c:6d} examples")
    print("=" * 60)
    print(f"Saved full audit report to: {out_file.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
