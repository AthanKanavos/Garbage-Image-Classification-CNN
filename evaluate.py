from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data import CLASS_NAMES, load_datasets
from src.utils import ensure_directory, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a garbage classifier.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--validation-split", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    output_dir = ensure_directory(args.output_dir or model_path.parent)

    _, val_ds = load_datasets(
        args.data_dir,
        (args.image_size, args.image_size),
        args.batch_size,
        args.validation_split,
        args.seed,
        False,
    )

    model = tf.keras.models.load_model(model_path)
    evaluation = model.evaluate(val_ds, return_dict=True)
    probabilities = model.predict(val_ds)
    predictions = np.argmax(probabilities, axis=1)
    labels = np.concatenate([y.numpy() for _, y in val_ds])

    indices = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(labels, predictions, labels=indices)
    report = classification_report(
        labels,
        predictions,
        labels=indices,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    save_json(
        {
            **{key: float(value) for key, value in evaluation.items()},
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        },
        output_dir / "evaluation.json",
    )

    plt.figure(figsize=(10, 8))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(indices, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(indices, CLASS_NAMES)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
