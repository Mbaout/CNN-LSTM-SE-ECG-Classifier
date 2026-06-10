"""Download MIT-BIH records and build a processed training subset.

This script creates:

    data/processed/mitbih_subset.csv
    data/sample/sample_ecg.csv

Example:
    python src/prepare_dataset.py --download --max-per-class 800

For a smaller quick subset:
    python src/prepare_dataset.py --records 100 106 109 118 119 124 --max-per-class 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import LABELS, SIGNAL_LENGTH, denoise_signal, zscore_normalize_signal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "mitdb"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "mitbih_subset.csv"
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "sample_ecg.csv"

ALL_MITDB_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107",
    "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

DEFAULT_SUBSET_RECORDS = [
    "100", "101", "106", "109", "111", "118", "119", "124",
    "200", "207", "208", "209", "212", "214", "231", "232",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Prepare a MIT-BIH ECG subset CSV.")
    parser.add_argument(
        "--records",
        nargs="+",
        default=DEFAULT_SUBSET_RECORDS,
        help="MIT-BIH record ids to use, or pass 'all' for all records.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download selected MIT-BIH records into data/raw/mitdb before processing.",
    )
    parser.add_argument(
        "--use-local",
        action="store_true",
        help="Read records from data/raw/mitdb instead of streaming from PhysioNet.",
    )
    parser.add_argument("--output", default=str(PROCESSED_PATH), help="Output processed CSV path.")
    parser.add_argument(
        "--sample-output",
        default=str(SAMPLE_PATH),
        help="Output sample ECG CSV path for Streamlit demo.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=800,
        help="Maximum samples kept for each label. Use 0 to keep all.",
    )
    parser.add_argument(
        "--denoise-method",
        choices=["none", "moving_average", "eemd"],
        default="moving_average",
        help="Denoising method applied before saving each 360-point segment.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def normalize_records(records: list[str]) -> list[str]:
    """Normalize record argument values."""

    if len(records) == 1 and records[0].lower() == "all":
        return ALL_MITDB_RECORDS
    unknown = sorted(set(records) - set(ALL_MITDB_RECORDS))
    if unknown:
        raise ValueError(f"Unknown MIT-BIH record ids: {unknown}")
    return records


def download_records(records: list[str], raw_dir: Path) -> None:
    """Download selected MIT-BIH files with wfdb."""

    import wfdb

    raw_dir.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database(
        "mitdb",
        dl_dir=str(raw_dir),
        records=records,
        annotators=["atr"],
        keep_subdirs=False,
        overwrite=False,
    )


def read_record_and_annotation(record_id: str, raw_dir: Path, use_local: bool):
    """Read one MIT-BIH ECG record and annotation."""

    import wfdb

    if use_local:
        record_path = raw_dir / record_id
        record = wfdb.rdrecord(str(record_path))
        annotation = wfdb.rdann(str(record_path), "atr")
    else:
        record = wfdb.rdrecord(record_id, pn_dir="mitdb")
        annotation = wfdb.rdann(record_id, "atr", pn_dir="mitdb")
    return record, annotation


def get_mlii_signal(record) -> np.ndarray:
    """Return the MLII lead when available; otherwise use the first signal."""

    signal_names = list(getattr(record, "sig_name", []) or [])
    lead_index = signal_names.index("MLII") if "MLII" in signal_names else 0
    return record.p_signal[:, lead_index].astype(np.float32)


def cut_segment(signal: np.ndarray, center: int, before: int = 179, after: int = 180) -> np.ndarray | None:
    """Cut a paper-style 360-point segment around an annotation sample."""

    start = int(center) - before
    end = int(center) + after + 1
    if start < 0 or end > len(signal):
        return None
    segment = signal[start:end]
    if len(segment) != SIGNAL_LENGTH:
        return None
    return zscore_normalize_signal(segment)


def collect_segments(
    records: list[str],
    raw_dir: Path,
    use_local: bool,
    denoise_method: str,
) -> pd.DataFrame:
    """Collect N/A/V/L/R heartbeat segments from selected records."""

    rows = []
    feature_names = [f"x_{index}" for index in range(SIGNAL_LENGTH)]

    for record_id in records:
        record, annotation = read_record_and_annotation(record_id, raw_dir, use_local=use_local)
        signal = get_mlii_signal(record)

        if denoise_method != "none":
            signal = denoise_signal(signal, method=denoise_method)

        for sample_index, symbol in zip(annotation.sample, annotation.symbol):
            if symbol not in LABELS:
                continue

            segment = cut_segment(signal, sample_index)
            if segment is None:
                continue

            row = {"record_id": record_id, "label": symbol}
            row.update({name: float(value) for name, value in zip(feature_names, segment)})
            rows.append(row)

    return pd.DataFrame(rows)


def limit_per_class(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    """Limit every label to at most max_per_class rows."""

    if max_per_class <= 0:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    parts = []
    for label in LABELS:
        class_df = df[df["label"] == label]
        if len(class_df) == 0:
            continue
        keep = min(max_per_class, len(class_df))
        parts.append(class_df.sample(n=keep, random_state=seed))

    if not parts:
        raise ValueError("No target heartbeat labels were collected.")

    return pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def save_sample_csv(df: pd.DataFrame, sample_output: Path) -> None:
    """Save one ECG row for the Streamlit upload demo."""

    feature_names = [f"x_{index}" for index in range(SIGNAL_LENGTH)]
    sample_output.parent.mkdir(parents=True, exist_ok=True)
    df[feature_names].head(1).to_csv(sample_output, index=False)


def main() -> None:
    """Build the processed MIT-BIH subset."""

    args = parse_args()
    records = normalize_records(args.records)
    output_path = Path(args.output)
    sample_output = Path(args.sample_output)

    if args.download:
        download_records(records, RAW_DIR)

    df = collect_segments(
        records=records,
        raw_dir=RAW_DIR,
        use_local=args.use_local or args.download,
        denoise_method=args.denoise_method,
    )
    df = limit_per_class(df, max_per_class=args.max_per_class, seed=args.seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    save_sample_csv(df, sample_output)

    print(f"Saved processed subset: {output_path}")
    print(f"Saved sample ECG: {sample_output}")
    print(df["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
