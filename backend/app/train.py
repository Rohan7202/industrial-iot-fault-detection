"""CLI: train and evaluate the full experiment, writing artifacts.

Usage
-----
    python -m app.train                  # uses data/industrial_fault_detection_data_1000.csv
    python -m app.train --csv path.csv   # any other CSV with the same schema
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .config import DEFAULT_DATASET_PATH
from .ml.experiment import run_experiment
from .schema import SchemaError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_DATASET_PATH))
    args = parser.parse_args(argv)

    try:
        df = pd.read_csv(args.csv)
    except FileNotFoundError:
        print(
            f"ERROR: dataset not found at {args.csv}\n"
            "Download it with:\n"
            "  kaggle datasets download -d ziya07/industrial-iot-fault-detection-dataset -p data/ --unzip",
            file=sys.stderr,
        )
        return 2

    try:
        payload = run_experiment(df, persist=True)
    except SchemaError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3

    d = payload["dataset"]
    print(f"Rows: {d['n_rows']}  Original labels: {d['original_label_counts']}")
    print(f"Binary labels: {d['binary_label_counts']}")
    print(f"Constant features dropped: {d['constant_features']}")
    print(f"Cells: {len(payload['cells'])}")
    print()
    header = f"{'model':22s} {'sigma':>5s} {'acc':>6s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'auc':>6s}"
    print(header)
    print("-" * len(header))
    for cell in payload["cells"]:
        print(
            f"{cell['model']:22s} {cell['test_sigma']:5.1f} "
            f"{cell['accuracy']:6.3f} {cell['precision']:6.3f} {cell['recall']:6.3f} "
            f"{cell['f1']:6.3f} {cell['roc_auc']:6.3f}"
        )
    print()
    print(json.dumps(payload["design"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
