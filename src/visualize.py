"""Visualization utilities for ECG signals and experiment results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from preprocess import LABELS


def ensure_parent(path: str | Path) -> Path:
    """Create parent directory and return a Path object."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_signal(signal: np.ndarray, output_path: str | Path, title: str = "ECG Signal") -> None:
    """Plot one ECG signal."""

    output_path = ensure_parent(output_path)
    plt.figure(figsize=(10, 3))
    plt.plot(np.asarray(signal).ravel(), linewidth=1.2)
    plt.title(title)
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_denoise_comparison(
    raw_signal: np.ndarray,
    denoised_signal: np.ndarray,
    output_path: str | Path,
) -> None:
    """Plot raw and denoised ECG signals."""

    output_path = ensure_parent(output_path)
    plt.figure(figsize=(10, 4))
    plt.plot(np.asarray(raw_signal).ravel(), label="Raw", linewidth=1.0, alpha=0.75)
    plt.plot(np.asarray(denoised_signal).ravel(), label="Denoised", linewidth=1.2)
    plt.title("ECG Denoising Comparison")
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_r_peaks(signal: np.ndarray, r_peaks: np.ndarray, output_path: str | Path) -> None:
    """Plot ECG signal with detected R peaks."""

    output_path = ensure_parent(output_path)
    signal = np.asarray(signal).ravel()
    r_peaks = np.asarray(r_peaks, dtype=int)
    plt.figure(figsize=(10, 3))
    plt.plot(signal, linewidth=1.1)
    if len(r_peaks) > 0:
        plt.scatter(r_peaks, signal[r_peaks], color="red", s=22, label="R peaks")
        plt.legend()
    plt.title("R Peak Detection")
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_training_curve(history: dict, output_path: str | Path, title: str) -> None:
    """Plot accuracy and loss curves from a Keras history dict."""

    output_path = ensure_parent(output_path)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.get("accuracy", []), label="train")
    plt.plot(history.get("val_accuracy", []), label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.get("loss", []), label="train")
    plt.plot(history.get("val_loss", []), label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: str | Path,
    labels: list[str] | None = None,
    title: str = "Confusion Matrix",
) -> None:
    """Plot a confusion matrix."""

    output_path = ensure_parent(output_path)
    labels = labels or LABELS

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    threshold = matrix.max() / 2.0 if matrix.size and matrix.max() > 0 else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            plt.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_model_comparison(rows: list[dict], output_path: str | Path) -> None:
    """Plot model accuracy and F1 comparison."""

    output_path = ensure_parent(output_path)
    model_names = [row["model"] for row in rows]
    accuracy = [row["accuracy"] for row in rows]
    f1 = [row["f1_score"] for row in rows]
    x = np.arange(len(model_names))
    width = 0.35

    plt.figure(figsize=(7, 4))
    plt.bar(x - width / 2, accuracy, width, label="Accuracy")
    plt.bar(x + width / 2, f1, width, label="Macro F1")
    plt.xticks(x, model_names)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("CNN-LSTM vs CNN-LSTM-SE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_probability_bar(probabilities: dict[str, float], output_path: str | Path) -> None:
    """Plot predicted class probabilities."""

    output_path = ensure_parent(output_path)
    labels = list(probabilities.keys())
    values = list(probabilities.values())
    plt.figure(figsize=(6, 3.5))
    plt.bar(labels, values)
    plt.ylim(0, 1.0)
    plt.ylabel("Probability")
    plt.title("Prediction Probabilities")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
