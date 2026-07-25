from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers


NUM_CLASSES = 12


def _conv(
    x: tf.Tensor,
    filters: int,
    name: str,
    batch_norm: bool = True,
) -> tf.Tensor:
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        activation=None if batch_norm else "relu",
        kernel_initializer="he_normal",
        name=f"{name}_conv",
    )(x)

    if batch_norm:
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
        x = layers.Activation("relu", name=f"{name}_relu")(x)

    return x


def _head(x: tf.Tensor) -> tf.Tensor:
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(0.50, name="dense_dropout")(x)
    x = layers.Dense(64, activation="relu", name="dense_64")(x)
    return layers.Dense(NUM_CLASSES, activation="softmax", name="prediction")(x)


def build_architecture_1(input_shape=(224, 224, 3)) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs
    for block, filters in enumerate((32, 64), 1):
        x = _conv(x, filters, f"block_{block}")
        x = layers.MaxPooling2D(2, name=f"block_{block}_pool")(x)
        x = layers.Dropout(0.25, name=f"block_{block}_dropout")(x)
    return Model(inputs, _head(x), name="garbage_architecture_1")


def build_architecture_2(input_shape=(224, 224, 3)) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs
    for block, filters in enumerate((32, 64), 1):
        x = _conv(x, filters, f"block_{block}")
        x = layers.Dropout(0.25, name=f"block_{block}_dropout")(x)
    return Model(inputs, _head(x), name="garbage_architecture_2")


def build_architecture_3(input_shape=(224, 224, 3)) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs
    for block, filters in enumerate((32, 64), 1):
        x = _conv(x, filters, f"block_{block}")
        x = layers.MaxPooling2D(2, name=f"block_{block}_pool")(x)
    return Model(inputs, _head(x), name="garbage_architecture_3")


def build_architecture_4(input_shape=(224, 224, 3)) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs
    for block, filters in enumerate((32, 64), 1):
        x = _conv(x, filters, f"block_{block}_conv_1", batch_norm=False)
        x = _conv(x, filters, f"block_{block}_conv_2", batch_norm=False)
        x = layers.BatchNormalization(name=f"block_{block}_bn")(x)
        x = layers.Activation("relu", name=f"block_{block}_relu")(x)
        x = layers.MaxPooling2D(2, name=f"block_{block}_pool")(x)
        x = layers.Dropout(0.25, name=f"block_{block}_dropout")(x)
    return Model(inputs, _head(x), name="garbage_architecture_4")


def build_model(architecture: int, input_shape=(224, 224, 3), learning_rate=1e-3):
    builders = {
        1: build_architecture_1,
        2: build_architecture_2,
        3: build_architecture_3,
        4: build_architecture_4,
    }
    if architecture not in builders:
        raise ValueError("architecture must be one of: 1, 2, 3, 4")

    model = builders[architecture](input_shape=input_shape)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
