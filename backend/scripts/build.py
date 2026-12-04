"""Render build hook: train the experiment if the real dataset is present.

The deploy must succeed whether or not the Kaggle CSV has been committed yet,
because the application has a legitimate "no dataset" state with a CSV upload
path. This script therefore never fails the build for a missing dataset - it
reports clearly and exits 0. Genuine training errors still exit non-zero so a
broken commit cannot ship silently.
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DATASET_FILENAME, DEFAULT_DATASET_PATH  # noqa: E402
from app.ml.experiment import run_experiment  # noqa: E402
from app.schema import SchemaError  # noqa: E402


def main() -> int:
    if not DEFAULT_DATASET_PATH.exists():
        print("=" * 72)
        print(f"BUILD NOTICE: {DATASET_FILENAME} is not present in data/.")
        print("The service will start in the 'dataset_missing' state and the UI")
        print("will offer a CSV upload. To bake results into the image, commit")
        print("the Kaggle CSV at data/" + DATASET_FILENAME + " and redeploy.")
        print("=" * 72)
        return 0

    import pandas as pd

    print(f"Training on {DEFAULT_DATASET_PATH} ...")
    try:
        payload = run_experiment(pd.read_csv(DEFAULT_DATASET_PATH), persist=True)
    except SchemaError as exc:
        print(f"BUILD ERROR: dataset rejected: {exc}", file=sys.stderr)
        return 1

    print(
        f"Trained {len(payload['cells'])} cells. "
        f"Constant features dropped: {payload['features']['constant_dropped']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
