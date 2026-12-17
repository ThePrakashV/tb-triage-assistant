import argparse
import json

import tensorflow as tf
from tensorflow.keras import layers

from app import config
from app.data import load_split
from app.model import BACKBONES, build_model, set_trainable


def make_dataset(x, y, training: bool):
    # Horizontal flip illa: heart idadhu pakkam dhaan irukkanum
    augment = tf.keras.Sequential([
        layers.RandomRotation(0.02, fill_mode="constant"),
        layers.RandomZoom(0.08, fill_mode="constant"),
        layers.RandomTranslation(0.03, 0.03, fill_mode="constant"),
        layers.RandomContrast(0.15),
    ])
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=config.SEED)
    ds = ds.batch(config.BATCH_SIZE).map(lambda a, b: (tf.cast(a, tf.float32), b))
    if training:
        ds = ds.map(lambda a, b: (tf.clip_by_value(augment(a, training=True), 0, 255), b))
    return ds.prefetch(tf.data.AUTOTUNE)


def fit(model, train_ds, val_ds, lr: float, epochs: int) -> dict:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=list(BACKBONES), default="densenet121")
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-epochs", type=int, default=15)
    parser.add_argument("--weights", default="imagenet", help="'none' = offline smoke test")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(config.SEED)
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    train_ds = make_dataset(x_train, y_train, True)
    val_ds = make_dataset(x_val, y_val, False)

    model = build_model(args.backbone, None if args.weights == "none" else args.weights)
    set_trainable(model, fine_tune=False)
    head = fit(model, train_ds, val_ds, 1e-3, args.head_epochs)
    set_trainable(model, fine_tune=True)
    fine = fit(model, train_ds, val_ds, 1e-5, args.fine_epochs)

    config.MODELS_DIR.mkdir(exist_ok=True)
    model.save(config.MODELS_DIR / f"{args.backbone}.keras")
    (config.MODELS_DIR / f"{args.backbone}_history.json").write_text(
        json.dumps({"head": head, "fine": fine}, indent=2)
    )
    print(f"Saved models/{args.backbone}.keras. Next: python -m app.calibrate")


if __name__ == "__main__":
    main()