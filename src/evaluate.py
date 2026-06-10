"""Model evaluation entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model

from preprocess import LABELS, load_dataset, split_dataset
from visualize import plot_confusion_matrix, plot_model_comparison


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "mitbih_subset.csv"
MODEL_DIR = PROJECT_ROOT / "results" / "models"
METRIC_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    """Compute classification metrics for predictions."""

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))

    per_class = []
    for index, label in enumerate(labels):
        per_class.append(
            {
                "label": label,
                "precision": precision[index],
                "recall": recall[index],
                "f1_score": f1[index],
                "support": int(support[index]),
            }
        )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def evaluate_model(
    model_name: str,
    data_path: str | Path = DEFAULT_DATA_PATH,
    allow_synthetic: bool = True,
    synthetic_samples_per_class: int = 80,
    seed: int = 42,
) -> dict:
    """Evaluate a saved model on the test split."""

    model_path = MODEL_DIR / f"{model_name}.h5"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    x, y, _ = load_dataset(
        data_path,
        allow_synthetic=allow_synthetic,
        synthetic_samples_per_class=synthetic_samples_per_class,
        seed=seed,
    )
    _, _, x_test, _, _, y_test = split_dataset(
        x,
        y,
        test_size=0.3,
        validation_size=0.15,
        seed=seed,
    )

    model = load_model(model_path)
    probabilities = model.predict(x_test, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    result = evaluate_predictions(y_test, y_pred, labels=LABELS)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(result["per_class"]).to_csv(METRIC_DIR / f"{model_name}_metrics.csv", index=False)
    plot_confusion_matrix(
        result["confusion_matrix"],
        FIGURE_DIR / f"confusion_matrix_{model_name}.png",
        labels=LABELS,
        title=f"Confusion Matrix - {model_name}",
    )

    summary = {
        "model": model_name,
        "accuracy": result["accuracy"],
        "precision": result["precision"],
        "recall": result["recall"],
        "f1_score": result["f1_score"],
    }
    pd.DataFrame([summary]).to_csv(METRIC_DIR / f"{model_name}_summary.csv", index=False)
    return summary


def compare_models(
    data_path: str | Path = DEFAULT_DATA_PATH,
    allow_synthetic: bool = True,
    synthetic_samples_per_class: int = 80,
    seed: int = 42,
) -> list[dict]:
    """Evaluate CNN-LSTM and CNN-LSTM-SE and save comparison artifacts."""

    rows = []
    for model_name in ["cnn_lstm", "cnn_lstm_se"]:
        rows.append(
            evaluate_model(
                model_name=model_name,
                data_path=data_path,
                allow_synthetic=allow_synthetic,
                synthetic_samples_per_class=synthetic_samples_per_class,
                seed=seed,
            )
        )

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(METRIC_DIR / "comparison.csv", index=False)
    plot_model_comparison(rows, FIGURE_DIR / "model_comparison.png")
    return rows


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Evaluate ECG classification models.")
    parser.add_argument("--model", choices=["cnn_lstm", "cnn_lstm_se"], help="Model to evaluate.")
    parser.add_argument("--compare", action="store_true", help="Compare CNN-LSTM and CNN-LSTM-SE.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Processed ECG CSV path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Disable synthetic fallback when the processed CSV is unavailable.",
    )
    parser.add_argument(
        "--synthetic-samples-per-class",
        type=int,
        default=80,
        help="Synthetic samples per class for pipeline debugging.",
    )
    return parser.parse_args()


def main() -> None:
    """Run evaluation from CLI."""

    args = parse_args()
    if args.compare:
        rows = compare_models(
            data_path=args.data,
            allow_synthetic=not args.no_synthetic,
            synthetic_samples_per_class=args.synthetic_samples_per_class,
            seed=args.seed,
        )
        print(pd.DataFrame(rows).to_string(index=False))
        return

    if not args.model:
        raise SystemExit("Please pass --model cnn_lstm, --model cnn_lstm_se, or --compare.")

    summary = evaluate_model(
        model_name=args.model,
        data_path=args.data,
        allow_synthetic=not args.no_synthetic,
        synthetic_samples_per_class=args.synthetic_samples_per_class,
        seed=args.seed,
    )
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
