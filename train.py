from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from src.data import compute_class_weights, load_datasets
from src.models import build_model
from src.utils import ensure_directory, save_history, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a garbage image classifier.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--architecture", type=int, choices=[1, 2, 3, 4], default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = ensure_directory(
        Path(args.output_dir) / f"architecture_{args.architecture}"
    )
    save_json(vars(args), output_dir / "config.json")

    train_ds, val_ds = load_datasets(
        args.data_dir,
        (args.image_size, args.image_size),
        args.batch_size,
        args.validation_split,
        args.seed,
        not args.no_augmentation,
    )

    class_weight = None
    if not args.no_class_weights:
        class_weight = compute_class_weights(args.data_dir)
        save_json(class_weight, output_dir / "class_weights.json")

    model = build_model(
        args.architecture,
        (args.image_size, args.image_size, 3),
        args.learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            output_dir / "best_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.CSVLogger(output_dir / "training_log.csv"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    model.save(output_dir / "final_model.keras")
    save_history(history, output_dir)

    results = model.evaluate(val_ds, return_dict=True)
    save_json(
        {key: float(value) for key, value in results.items()},
        output_dir / "validation_metrics.json",
    )


if __name__ == "__main__":
    main()
