"""Training entry point.

Usage:
    python src/train.py --model cnn_lstm
    python src/train.py --model cnn_lstm_se
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from evaluate import evaluate_predictions
from models import get_model
from preprocess import LABELS, balance_classes, load_dataset, split_dataset
from visualize import plot_confusion_matrix, plot_training_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "mitbih_subset.csv"
MODEL_DIR = PROJECT_ROOT / "results" / "models"
METRIC_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train ECG arrhythmia classification models.")
    parser.add_argument(
        "--model",
        choices=["cnn_lstm", "cnn_lstm_se"],
        required=True,
        help="Model to train.",
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Processed ECG CSV path.")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=150, help="Batch size. Paper uses 150.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0003,
        help="Learning rate (default 0.0003; paper uses 0.001 on the full dataset, "
        "lowered here for the smaller training subset).",
    )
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
    parser.add_argument(
        "--balance",
        choices=["none", "oversample", "undersample"],
        default="oversample",
        help="Class balancing strategy.",
    )
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict:
    """Train one model and save artifacts."""

    # Fix all random seeds for reproducible training.
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    x, y, _ = load_dataset(
        args.data,
        allow_synthetic=not args.no_synthetic,
        synthetic_samples_per_class=args.synthetic_samples_per_class,
        seed=args.seed,
    )
    x, y = balance_classes(x, y, strategy=args.balance, seed=args.seed)
    x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(
        x,
        y,
        test_size=0.3,
        validation_size=0.15,
        seed=args.seed,
    )

    model = get_model(args.model, learning_rate=args.learning_rate)
    model_path = MODEL_DIR / f"{args.model}.keras"
    history_path = METRIC_DIR / f"{args.model}_history.csv"

    callbacks = [
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            mode="max",
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=30,
            min_delta=1e-4,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=12,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(str(history_path)),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    probabilities = model.predict(x_test, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    result = evaluate_predictions(y_test, y_pred, labels=LABELS)

    metric_path = METRIC_DIR / f"{args.model}_metrics.csv"
    pd.DataFrame(result["per_class"]).to_csv(metric_path, index=False)

    summary = {
        "model": args.model,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    summary_path = METRIC_DIR / f"{args.model}_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    plot_training_curve(
        history.history,
        FIGURE_DIR / f"training_curve_{args.model}.png",
        title=f"Training Curve - {args.model}",
    )
    plot_confusion_matrix(
        result["confusion_matrix"],
        FIGURE_DIR / f"confusion_matrix_{args.model}.png",
        labels=LABELS,
        title=f"Confusion Matrix - {args.model}",
    )

    return summary


def main() -> None:
    """Run training from CLI."""

    args = parse_args()
    summary = train(args)
    print("Training completed.")
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
