"""ECG preprocessing utilities.

The project expects processed heartbeat samples in this format:

    record_id,label,x_0,x_1,...,x_359

Each row is one ECG heartbeat segment with 360 sampling points. The functions in
this file also include a small synthetic data generator so the software pipeline
can be tested before the real MIT-BIH subset is prepared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SIGNAL_LENGTH = 360
LABELS = ["N", "A", "V", "L", "R"]
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}


def feature_columns(columns: Iterable[str]) -> list[str]:
    """Return ECG feature columns sorted by numeric suffix."""

    features = [column for column in columns if column.startswith("x_")]
    return sorted(features, key=lambda name: int(name.split("_", 1)[1]))


def zscore_normalize_signal(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize one ECG signal to zero mean and unit variance."""

    signal = np.asarray(signal, dtype=np.float32)
    return (signal - signal.mean()) / (signal.std() + eps)


def denoise_signal(signal: np.ndarray, method: str = "moving_average") -> np.ndarray:
    """Denoise one ECG signal.

    The paper uses EEMD. This function supports an EEMD branch when PyEMD is
    installed and falls back to a light moving-average smoother for demos.
    """

    signal = np.asarray(signal, dtype=np.float32)
    if method == "none":
        return signal

    if method == "eemd":
        try:
            from PyEMD import EEMD

            eemd = EEMD()
            imfs = eemd.eemd(signal)
            if len(imfs) <= 2:
                return signal
            return np.sum(imfs[1:], axis=0).astype(np.float32)
        except Exception:
            return denoise_signal(signal, method="moving_average")

    window = 5
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(signal, kernel, mode="same").astype(np.float32)


def detect_r_peaks(signal: np.ndarray, sampling_rate: int = 360) -> np.ndarray:
    """Detect approximate R peaks using a simple peak detector."""

    signal = zscore_normalize_signal(signal)
    distance = max(1, sampling_rate // 3)
    threshold = max(0.5, float(np.percentile(signal, 90)))

    try:
        from scipy.signal import find_peaks

        peaks, _ = find_peaks(signal, height=threshold, distance=distance)
        return peaks.astype(int)
    except Exception:
        peaks: list[int] = []
        last_peak = -distance
        for index in range(1, len(signal) - 1):
            is_peak = signal[index] > signal[index - 1] and signal[index] > signal[index + 1]
            if is_peak and signal[index] >= threshold and index - last_peak >= distance:
                peaks.append(index)
                last_peak = index
        return np.asarray(peaks, dtype=int)


def segment_heartbeats(
    signal: np.ndarray,
    r_peaks: Iterable[int],
    before: int = 179,
    after: int = 180,
) -> np.ndarray:
    """Cut 360-point heartbeat segments around R peaks."""

    signal = np.asarray(signal, dtype=np.float32)
    segments = []
    for peak in r_peaks:
        start = int(peak) - before
        end = int(peak) + after + 1
        if start >= 0 and end <= len(signal):
            segments.append(zscore_normalize_signal(signal[start:end]))
    return np.asarray(segments, dtype=np.float32)


def load_processed_csv(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load a processed ECG heartbeat CSV file."""

    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    features = feature_columns(df.columns)

    if "label" not in df.columns:
        raise ValueError("Processed CSV must contain a 'label' column.")
    if len(features) != SIGNAL_LENGTH:
        raise ValueError(
            f"Processed CSV must contain {SIGNAL_LENGTH} feature columns "
            f"from x_0 to x_{SIGNAL_LENGTH - 1}; found {len(features)}."
        )

    unknown_labels = sorted(set(df["label"]) - set(LABELS))
    if unknown_labels:
        raise ValueError(f"Unsupported labels found: {unknown_labels}")

    x = df[features].to_numpy(dtype=np.float32)
    y = df["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
    return x[..., np.newaxis], y, df


def generate_synthetic_ecg(label: str, rng: np.random.Generator) -> np.ndarray:
    """Generate one ECG-like heartbeat for pipeline debugging."""

    t = np.arange(SIGNAL_LENGTH, dtype=np.float32)

    def gaussian(center: float, width: float, amplitude: float) -> np.ndarray:
        return amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)

    signal = 0.03 * np.sin(2 * np.pi * t / SIGNAL_LENGTH * 2.0)

    if label == "N":
        signal += gaussian(115, 12, 0.12)
        signal += gaussian(165, 5, -0.22)
        signal += gaussian(180, 4, 1.15)
        signal += gaussian(194, 6, -0.32)
        signal += gaussian(250, 24, 0.32)
    elif label == "A":
        signal += gaussian(95, 10, 0.20)
        signal += gaussian(162, 5, -0.18)
        signal += gaussian(176, 4, 1.00)
        signal += gaussian(190, 6, -0.28)
        signal += gaussian(238, 20, 0.28)
    elif label == "V":
        signal += gaussian(170, 14, -0.55)
        signal += gaussian(190, 20, 1.35)
        signal += gaussian(225, 20, -0.45)
        signal += gaussian(270, 30, -0.18)
    elif label == "L":
        signal += gaussian(116, 12, 0.08)
        signal += gaussian(162, 8, -0.20)
        signal += gaussian(182, 9, 0.75)
        signal += gaussian(205, 11, 0.52)
        signal += gaussian(245, 26, 0.22)
    elif label == "R":
        signal += gaussian(112, 12, 0.10)
        signal += gaussian(160, 6, -0.16)
        signal += gaussian(176, 5, 0.90)
        signal += gaussian(194, 5, -0.45)
        signal += gaussian(212, 7, 0.72)
        signal += gaussian(255, 24, 0.26)
    else:
        raise ValueError(f"Unsupported label: {label}")

    signal += rng.normal(0, 0.035, size=SIGNAL_LENGTH)
    signal += rng.normal(0, 0.02) * np.sin(2 * np.pi * t / SIGNAL_LENGTH)
    return zscore_normalize_signal(signal)


def generate_synthetic_dataset(
    samples_per_class: int = 80,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Generate a balanced synthetic ECG dataset for code-level demos."""

    rng = np.random.default_rng(seed)
    rows = []
    samples = []
    labels = []

    for label in LABELS:
        for sample_index in range(samples_per_class):
            signal = generate_synthetic_ecg(label, rng)
            record_id = f"synthetic_{label}_{sample_index:04d}"
            rows.append({"record_id": record_id, "label": label})
            samples.append(signal)
            labels.append(LABEL_TO_INDEX[label])

    feature_names = [f"x_{index}" for index in range(SIGNAL_LENGTH)]
    feature_df = pd.DataFrame(samples, columns=feature_names)
    meta_df = pd.DataFrame(rows)
    df = pd.concat([meta_df, feature_df], axis=1)

    x = np.asarray(samples, dtype=np.float32)[..., np.newaxis]
    y = np.asarray(labels, dtype=np.int64)
    return x, y, df


def load_dataset(
    csv_path: str | Path,
    allow_synthetic: bool = True,
    synthetic_samples_per_class: int = 80,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load the processed dataset or generate synthetic data as fallback."""

    csv_path = Path(csv_path)
    try:
        if csv_path.exists() and csv_path.stat().st_size > 0:
            return load_processed_csv(csv_path)
    except Exception:
        if not allow_synthetic:
            raise

    if allow_synthetic:
        return generate_synthetic_dataset(
            samples_per_class=synthetic_samples_per_class,
            seed=seed,
        )

    raise FileNotFoundError(f"Dataset not found or invalid: {csv_path}")


def balance_classes(
    x: np.ndarray,
    y: np.ndarray,
    strategy: str = "oversample",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Balance class counts by random over-sampling or under-sampling."""

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    if strategy == "none" or len(set(counts.tolist())) == 1:
        return x, y

    target = counts.max() if strategy == "oversample" else counts.min()
    selected_indices = []
    for cls in classes:
        cls_indices = np.flatnonzero(y == cls)
        replace = len(cls_indices) < target
        chosen = rng.choice(cls_indices, size=target, replace=replace)
        selected_indices.extend(chosen.tolist())

    rng.shuffle(selected_indices)
    return x[selected_indices], y[selected_indices]


def split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    validation_size: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create train, validation and test splits."""

    try:
        from sklearn.model_selection import train_test_split

        x_train_val, x_test, y_train_val, y_test = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
        relative_val_size = validation_size / (1.0 - test_size)
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=relative_val_size,
            random_state=seed,
            stratify=y_train_val,
        )
        return x_train, x_val, x_test, y_train, y_val, y_test
    except Exception:
        rng = np.random.default_rng(seed)
        train_indices = []
        val_indices = []
        test_indices = []
        for cls in np.unique(y):
            cls_indices = np.flatnonzero(y == cls)
            rng.shuffle(cls_indices)
            n_test = int(round(len(cls_indices) * test_size))
            n_val = int(round(len(cls_indices) * validation_size))
            test_indices.extend(cls_indices[:n_test])
            val_indices.extend(cls_indices[n_test : n_test + n_val])
            train_indices.extend(cls_indices[n_test + n_val :])

        return (
            x[train_indices],
            x[val_indices],
            x[test_indices],
            y[train_indices],
            y[val_indices],
            y[test_indices],
        )


def save_processed_dataset(df: pd.DataFrame, csv_path: str | Path) -> None:
    """Save a processed ECG DataFrame."""

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def load_sample_signal(csv_path: str | Path) -> np.ndarray:
    """Load one ECG signal from a sample CSV file."""

    df = pd.read_csv(csv_path)
    features = feature_columns(df.columns)
    if len(features) >= SIGNAL_LENGTH:
        signal = df[features[:SIGNAL_LENGTH]].iloc[0].to_numpy(dtype=np.float32)
    elif df.shape[1] == 1 and len(df) >= SIGNAL_LENGTH:
        signal = df.iloc[:SIGNAL_LENGTH, 0].to_numpy(dtype=np.float32)
    else:
        numeric = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32).ravel()
        if len(numeric) < SIGNAL_LENGTH:
            raise ValueError(f"Sample CSV must contain at least {SIGNAL_LENGTH} numeric values.")
        signal = numeric[:SIGNAL_LENGTH]

    return zscore_normalize_signal(signal)
