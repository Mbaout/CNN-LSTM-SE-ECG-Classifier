"""Streamlit demo for ECG arrhythmia classification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess import (  # noqa: E402
    LABELS,
    denoise_signal,
    zscore_normalize_signal,
)
from predict import prepare_signal  # noqa: E402


MODEL_PATH = PROJECT_ROOT / "results" / "models" / "cnn_lstm_se.keras"


def _load_demo_signal(label: str) -> np.ndarray:
    """Load one real ECG sample for the given label from the processed dataset."""

    csv_path = PROJECT_ROOT / "data" / "processed" / "mitbih_subset.csv"
    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path)
        class_df = df[df["label"] == label]
        if len(class_df) > 0:
            row = class_df.sample(1, random_state=42).iloc[0]
            feature_cols = [c for c in df.columns if c.startswith("x_")]
            feature_cols = sorted(feature_cols, key=lambda name: int(name.split("_", 1)[1]))
            signal = row[feature_cols[:360]].to_numpy(dtype=np.float32)
            return zscore_normalize_signal(signal)
    # Fallback: synthetic
    from preprocess import generate_synthetic_ecg

    return generate_synthetic_ecg(label, np.random.default_rng(42))

LABEL_NAMES = {
    "N": "正常心拍",
    "A": "房性早搏",
    "V": "室性早搏",
    "L": "左束支传导阻滞",
    "R": "右束支传导阻滞",
}


def read_uploaded_signal(uploaded_file) -> np.ndarray:
    """Read one 360-point ECG signal from an uploaded CSV."""

    df = pd.read_csv(uploaded_file)
    feature_cols = [col for col in df.columns if col.startswith("x_")]
    feature_cols = sorted(feature_cols, key=lambda name: int(name.split("_", 1)[1]))

    if len(feature_cols) >= 360:
        signal = df[feature_cols[:360]].iloc[0].to_numpy(dtype=np.float32)
    else:
        numeric = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32).ravel()
        if len(numeric) < 360:
            raise ValueError("上传的 CSV 至少需要包含 360 个数值型 ECG 采样点。")
        signal = numeric[:360]

    return zscore_normalize_signal(signal)


@st.cache_resource
def load_keras_model(model_path: str):
    """Load a Keras model with Streamlit cache."""

    from tensorflow.keras.models import load_model

    return load_model(model_path)


def show_probability_table(probabilities: np.ndarray) -> None:
    """Show prediction probabilities as chart and table."""

    prob_df = pd.DataFrame(
        {
            "label": LABELS,
            "meaning": [LABEL_NAMES[label] for label in LABELS],
            "probability": probabilities,
        }
    )
    st.bar_chart(prob_df.set_index("label")["probability"], height=260)
    st.dataframe(
        prob_df.assign(probability=lambda df: (df["probability"] * 100).round(2)),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    """Run the Streamlit application."""

    st.set_page_config(
        page_title="ECG Arrhythmia Classification",
        layout="wide",
    )

    st.title("基于 CNN-LSTM-SE 的心律失常分类系统")

    with st.sidebar:
        st.header("输入设置")
        uploaded_file = st.file_uploader("上传 ECG CSV 文件", type=["csv"])
        use_demo = st.checkbox("使用内置演示 ECG", value=uploaded_file is None)
        demo_label = st.selectbox("演示 ECG 类别", LABELS, format_func=lambda label: f"{label} - {LABEL_NAMES[label]}")

    try:
        if uploaded_file is not None and not use_demo:
            signal = read_uploaded_signal(uploaded_file)
        elif uploaded_file is not None and use_demo is False:
            signal = read_uploaded_signal(uploaded_file)
        else:
            signal = _load_demo_signal(demo_label)
    except Exception as exc:
        st.error(f"读取 ECG 数据失败：{exc}")
        return

    denoised_signal = denoise_signal(signal, method="moving_average")
    denoised_signal = zscore_normalize_signal(denoised_signal)

    st.header("模型预测 (CNN-LSTM-SE)")
    if not MODEL_PATH.exists():
        st.warning(
            f"暂未找到 CNN-LSTM-SE 模型文件：`{MODEL_PATH}`。"
            "请先完成模型训练，再返回本页面进行预测。"
        )
    else:
        model = load_keras_model(str(MODEL_PATH))
        model_input = prepare_signal(denoised_signal, denoise_method="none")
        probabilities = model.predict(model_input, verbose=0)[0]
        predicted_label = LABELS[int(np.argmax(probabilities))]

        metric_a, metric_b = st.columns(2)
        metric_a.metric("预测类别", predicted_label)
        metric_b.metric("类别含义", LABEL_NAMES[predicted_label])
        show_probability_table(probabilities)



if __name__ == "__main__":
    main()
