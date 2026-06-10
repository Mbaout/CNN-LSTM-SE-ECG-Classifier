"""Export single-heartbeat CSVs from the test split for Streamlit upload testing.

Usage:
    python test/export_test_csv.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ── project root ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
import sys
sys.path.insert(0, str(SRC))

from preprocess import LABELS, load_dataset, split_dataset


def main() -> None:
    csv_path = PROJECT_ROOT / "data" / "processed" / "mitbih_subset.csv"
    out_dir = Path(__file__).resolve().parent / "sample_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y, _ = load_dataset(csv_path, allow_synthetic=False, seed=42)
    # keep the same split used during training
    _, _, x_test, _, _, y_test = split_dataset(
        x, y, test_size=0.3, validation_size=0.15, seed=42,
    )

    feature_names = [f"x_{i}" for i in range(360)]

    for label in LABELS:
        idx = np.flatnonzero(y_test == LABELS.index(label))[0]
        signal = x_test[idx].ravel()
        df = pd.DataFrame([signal], columns=feature_names)
        out_path = out_dir / f"test_{label}.csv"
        df.to_csv(out_path, index=False)
        print(out_path)


if __name__ == "__main__":
    main()
