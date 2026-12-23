"""Build the RadGenome training and test sets from the released files."""

import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import radgenome_cohort
from src.volumes import prepare_volume


def prepare_dataset(args):
    (args.output / "volumes").mkdir(parents=True, exist_ok=True)
    prepare = partial(prepare_volume, dataset=args.radgenome, output=args.output)
    with Pool(args.workers) as workers:
        for split in ("train", "test"):
            rows = radgenome_cohort(args.radgenome / "radgenome_files", args.ct_rate, split)
            with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            names = [row["id"] for row in rows]
            for i, _ in enumerate(workers.imap_unordered(prepare, names), 1):
                if i % 100 == 0 or i == len(names):
                    print(f"{split} {i}/{len(names)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radgenome", type=Path, required=True)
    parser.add_argument("--ct-rate", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=1)
    prepare_dataset(parser.parse_args())
