"""Read the dataset tables in evaluation order."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "ds_configs"
RADGENOME = json.loads((CONFIGS / "radgenome.json").read_text(encoding="utf-8"))
CTRG = json.loads((CONFIGS / "ctrg.json").read_text(encoding="utf-8"))
HIERARCHY = json.loads((CONFIGS / "hierarchy.json").read_text(encoding="utf-8"))
DISEASES = tuple(RADGENOME["labels"])


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def calibration(name):
    patient = name.rsplit("_", 2)[0]
    digest = hashlib.sha256(f"{RADGENOME['calibration_seed']}:{patient}".encode()).digest()
    return int.from_bytes(digest, "big") / 2**256 < RADGENOME["calibration_fraction"]


def radgenome_cohort(reports_dir, ct_rate, split):
    train = split == "train"
    prefix = "train" if train else "validation"
    reports = {
        row["Volumename"]: row["Sentence"]
        for row in csv_rows(reports_dir / f"{prefix}_region_report.csv")
        if row["Anatomy"] == ""
    }
    label_file = "train_predicted_labels.csv" if train else "valid_predicted_labels.csv"
    labels = {
        row["VolumeName"]: [int(row[key]) for key in DISEASES]
        for row in csv_rows(ct_rate / label_file)
    }
    if train:
        exclusions = (ct_rate / "no_chest_train.txt").read_text().splitlines()
        eligible = (reports.keys() & labels.keys()) - {Path(s.strip()).name for s in exclusions}
        names = sorted((n for n in eligible if n.endswith("_1.nii.gz")),
                       key=lambda n: (calibration(n), n))
    else:
        first = {}
        for row in csv_rows(ct_rate / "validation_reports.csv"):
            first.setdefault(row["Findings_EN"], row["VolumeName"])
        names = first.values()
    return [
        dict(id=n, report=reports[n], labels=labels[n], calibration=train and calibration(n))
        for n in names
    ]


def ctrg_cohort(annotation, split):
    with annotation.open(encoding="utf-8") as file:
        groups = json.load(file)
    records = {item["id"]: item for group in groups.values() for item in group}
    rows = []
    for case in csv_rows(split):
        item = records[case["AccNum"]]
        rows.append(dict(id=item["id"], report=item["finding"], impression=item["impression"]))
    return rows


def test_cases(dataset, paths):
    paths = {key: ROOT / path for key, path in json.loads(paths.read_text(encoding="utf-8")).items()}
    if dataset == "radgenome":
        return radgenome_cohort(paths["radgenome_reports"], paths["ct_rate"], "test")
    return ctrg_cohort(paths["ctrg_annotation"], paths["ctrg_split"])
