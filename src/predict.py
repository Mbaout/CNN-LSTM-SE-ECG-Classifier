"""Single ECG prediction utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from preprocess import INDEX_TO_LABEL, LABELS, denoise_signal, load_sample_signal, zscore_normalize_signal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "results" / "models" / "cnn_lstm_se.h5"
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "sample_ecg.csv"


def prepare_signal(signal: np.ndarray, denoise_method: str = "moving_average") -> np.ndarray:
    """Prepare one ECG signal as model input."""

    signal = np.asarray(signal, dtype=np.float32).ravel()
    if len(signal) != 360:
        raise ValueError("The prediction signal must contain exactly 360 values.")
    signal = denoise_signal(signal, method=denoise_method)
    signal = zscore_normalize_signal(signal)
    return signal[np.newaxis, ..., np.newaxis]


def predict_signal(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    csv_path: str | Path = DEFAULT_SAMPLE_PATH,
    denoise_method: str = "moving_average",
) -> dict:
    """Predict the arrhythmia class for one sample CSV."""

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    signal = load_sample_signal(csv_path)
    model_input = prepare_signal(signal, denoise_method=denoise_method)
    model = load_model(model_path)
    probabilities = model.predict(model_input, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_label": INDEX_TO_LABEL[predicted_index],
        "probabilities": {
            label: float(probabilities[index])
            for index, label in enumerate(LABELS)
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Predict one ECG heartbeat CSV.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Saved Keras model path.")
    parser.add_argument("--input", default=str(DEFAULT_SAMPLE_PATH), help="Input ECG sample CSV.")
    parser.add_argument(
        "--denoise-method",
        choices=["none", "moving_average", "eemd"],
        default="moving_average",
        help="Denoising method used before prediction.",
    )
    return parser.parse_args()


def main() -> None:
    """Run prediction from CLI."""

    args = parse_args()
    result = predict_signal(
        model_path=args.model_path,
        csv_path=args.input,
        denoise_method=args.denoise_method,
    )
    print("Predicted label:", result["predicted_label"])
    print(pd.DataFrame([result["probabilities"]]).to_string(index=False))


if __name__ == "__main__":
    main()
