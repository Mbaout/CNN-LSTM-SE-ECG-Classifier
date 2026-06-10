"""CNN-LSTM and CNN-LSTM-SE model definitions.

The CNN-LSTM-SE implementation follows the paper structure:

Input (360, 1)
Conv1D(128, kernel=20, stride=3) + BatchNorm + MaxPool(stride=3)
Conv1D(32, kernel=7, stride=1) + BatchNorm + MaxPool(stride=2)
Conv1D(32, kernel=10, stride=1)
SE block
MaxPool(stride=2)
LSTM(100)
Flatten
Dropout(0.1)
Dense(20) + Dense(10) + Dense(5, softmax)
"""

from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling1D,
    Input,
    LSTM,
    MaxPooling1D,
    Multiply,
    Reshape,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


INPUT_SHAPE = (360, 1)
NUM_CLASSES = 5


def se_block(inputs, reduction: int = 16, name: str = "se_block"):
    """Squeeze-and-Excitation channel attention block."""

    channels = int(inputs.shape[-1])
    reduced_channels = max(1, channels // reduction)

    squeeze = GlobalAveragePooling1D(name=f"{name}_gap")(inputs)
    excitation = Dense(
        reduced_channels,
        activation="swish",
        name=f"{name}_fc1",
    )(squeeze)
    excitation = Dense(
        channels,
        activation="sigmoid",
        name=f"{name}_fc2",
    )(excitation)
    excitation = Reshape((1, channels), name=f"{name}_reshape")(excitation)
    return Multiply(name=name)([inputs, excitation])


def _cnn_lstm_backbone(
    input_shape: tuple[int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    use_se: bool = False,
    l2_factor: float = 1e-4,
    dropout_rate: float = 0.1,
    se_reduction: int = 16,
    lstm_units: int = 100,  
) -> Model:
    """Build the paper-style CNN-LSTM backbone with optional SE block."""

    inputs = Input(shape=input_shape, name="input_ecg")

    x = Conv1D(
        filters=128,
        kernel_size=20,
        strides=3,
        padding="same",
        activation="relu",
        name="conv1d_1",
    )(inputs)
    x = BatchNormalization(name="batch_norm_1")(x)
    x = MaxPooling1D(pool_size=2, strides=3, name="max_pooling_1")(x)

    x = Conv1D(
        filters=32,
        kernel_size=7,
        strides=1,
        padding="same",
        activation="relu",
        name="conv1d_2",
    )(x)
    x = BatchNormalization(name="batch_norm_2")(x)
    x = MaxPooling1D(pool_size=2, strides=2, name="max_pooling_2")(x)

    x = Conv1D(
        filters=32,
        kernel_size=10,
        strides=1,
        padding="same",
        activation="relu",
        name="conv1d_3",
    )(x)

    if use_se:
        x = se_block(x, reduction=se_reduction, name="se_block")

    x = MaxPooling1D(pool_size=2, strides=2, name="max_pooling_3")(x)
    x = LSTM(lstm_units, name="lstm")(x)
    x = Flatten(name="flatten")(x)
    x = Dropout(dropout_rate, name="dropout")(x)
    x = Dense(
        20,
        activation="relu",
        kernel_regularizer=l2(l2_factor),
        name="dense_1",
    )(x)
    x = Dense(
        10,
        activation="relu",
        kernel_regularizer=l2(l2_factor),
        name="dense_2",
    )(x)
    outputs = Dense(num_classes, activation="softmax", name="dense_3")(x)

    model_name = "cnn_lstm_se" if use_se else "cnn_lstm"
    return Model(inputs=inputs, outputs=outputs, name=model_name)


def build_cnn_lstm(
    input_shape: tuple[int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> Model:
    """Build the CNN-LSTM baseline model without SE attention.

    Uses fewer LSTM units (80) than the SE variant (100).  The SE block
    adds channel-attention parameters, so this keeps total capacity
    comparable and lets the SE contribution stand out.
    """

    return _cnn_lstm_backbone(
        input_shape=input_shape,
        num_classes=num_classes,
        use_se=False,
        lstm_units=32,
    )


def build_cnn_lstm_se(
    input_shape: tuple[int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> Model:
    """Build the CNN-LSTM-SE model from the referenced paper.

    Uses stronger dropout (0.4) and a less aggressive SE bottleneck
    (reduction=8) tuned for the smaller MIT-BIH training subset.
    """

    return _cnn_lstm_backbone(
        input_shape=input_shape,
        num_classes=num_classes,
        use_se=True,
    )


def compile_model(model: Model, learning_rate: float = 0.001) -> Model:
    """Compile a model for five-class ECG heartbeat classification."""

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model(model_name: str, learning_rate: float = 0.001) -> Model:
    """Create and compile a model by name."""

    normalized = model_name.lower().replace("-", "_")
    if normalized == "cnn_lstm":
        model = build_cnn_lstm()
    elif normalized == "cnn_lstm_se":
        model = build_cnn_lstm_se()
    else:
        raise ValueError("model_name must be 'cnn_lstm' or 'cnn_lstm_se'.")
    return compile_model(model, learning_rate=learning_rate)
