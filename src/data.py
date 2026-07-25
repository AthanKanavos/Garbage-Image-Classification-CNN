from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


AUTOTUNE = tf.data.AUTOTUNE
CLASS_NAMES = [
    "battery", "biological", "brown-glass", "cardboard",
    "clothes", "green-glass", "metal", "paper",
    "plastic", "shoes", "trash", "white-glass",
]


def _normalize(name: str) -> str:
    return name.lower().replace(" ", "").replace("-", "").replace("_", "")


def _resolve_class_directories(data_dir: Path) -> Dict[str, Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    available = {
        _normalize(path.name): path
        for path in data_dir.iterdir()
        if path.is_dir()
    }

    resolved = {}
    missing = []
    for class_name in CLASS_NAMES:
        key = _normalize(class_name)
        if key not in available:
            missing.append(class_name)
        else:
            resolved[class_name] = available[key]

    if missing:
        raise FileNotFoundError(f"Missing class folders: {missing}")

    return resolved


def _augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.12),
        ],
        name="data_augmentation",
    )


def _prepare(dataset, training: bool, use_augmentation: bool):
    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)

    if training and use_augmentation:
        augment = _augmentation()

        def preprocess(images, labels):
            images = tf.cast(images, tf.float32)
            images = augment(images, training=True)
            return rescale(images), labels
    else:
        def preprocess(images, labels):
            images = tf.cast(images, tf.float32)
            return rescale(images), labels

    return dataset.map(preprocess, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def load_datasets(
    data_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 64,
    validation_split: float = 0.20,
    seed: int = 42,
    use_augmentation: bool = True,
):
    data_dir = Path(data_dir)
    class_dirs = _resolve_class_directories(data_dir)
    ordered_actual_names = [class_dirs[name].name for name in CLASS_NAMES]

    common = dict(
        labels="inferred",
        label_mode="int",
        class_names=ordered_actual_names,
        color_mode="rgb",
        image_size=image_size,
        batch_size=batch_size,
        validation_split=validation_split,
        seed=seed,
    )

    train_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir, subset="training", shuffle=True, **common
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir, subset="validation", shuffle=False, **common
    )

    return (
        _prepare(train_raw, True, use_augmentation),
        _prepare(val_raw, False, False),
    )


def compute_class_weights(data_dir: str | Path) -> Dict[int, float]:
    class_dirs = _resolve_class_directories(Path(data_dir))
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    labels = []

    for index, name in enumerate(CLASS_NAMES):
        count = sum(
            1 for path in class_dirs[name].rglob("*")
            if path.is_file() and path.suffix.lower() in valid_extensions
        )
        labels.extend([index] * count)

    if not labels:
        raise ValueError("No images found in dataset.")

    labels_array = np.asarray(labels)
    classes = np.unique(labels_array)
    weights = compute_class_weight("balanced", classes=classes, y=labels_array)
    return {int(c): float(w) for c, w in zip(classes, weights)}
