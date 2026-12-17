"""Raspberry Pi / edge-ku float16 TFLite models."""
import json

import tensorflow as tf

from app import config


def main() -> None:
    meta = json.loads(config.ENSEMBLE.read_text())
    for m in meta["models"]:
        model = tf.keras.models.load_model(config.MODELS_DIR / m["file"])
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
        out = config.MODELS_DIR / m["file"].replace(".keras", ".tflite")
        out.write_bytes(conv.convert())
        print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()