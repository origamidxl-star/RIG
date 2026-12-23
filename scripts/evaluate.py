"""Score a local prediction CSV against downloaded reference reports."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.language import language_metrics
from src.data import ROOT, csv_rows, test_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["radgenome", "ctrg"])
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.json")
    parser.add_argument("--predictions", type=Path, help="CSV with index and report columns")
    parser.add_argument("--classifier", type=Path, help="RadBertClassifier.pth for clinical scores")
    parser.add_argument("--base", default="zzxslp/RadBERT-RoBERTa-4m")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    rows = test_cases(args.dataset, args.paths)
    source = args.predictions or ROOT / "results" / f"{args.dataset}_predictions.csv"
    records = sorted(csv_rows(source), key=lambda row: int(row["index"]))
    if [int(row["index"]) for row in records] != list(range(1, len(rows) + 1)):
        parser.error(f"Expected one prediction for each index from 1 to {len(rows)}")
    reports = [row["report"] for row in records]
    scores = language_metrics(args.dataset, [row["report"] for row in rows], reports)
    if args.classifier:
        from evaluation.clinical import clinical_metrics
        scores.update(clinical_metrics(args.dataset, rows, reports, args.classifier,
                                       args.base, args.device))
    print(json.dumps({name: round(float(value) * 100, 2) for name, value in scores.items()}, indent=2))


if __name__ == "__main__":
    main()
