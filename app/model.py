import tensorflow as tf
from tensorflow.keras import layers

from app.config import IMG_SIZE

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "densenet121": {
        "app": tf.keras.applications.DenseNet121,
        "cam_layer": "relu",
        "fine_tune": ("conv5",),
        "own_norm": True,
    },
    "efficientnetb0": {
        "app": tf.keras.applications.EfficientNetB0,   # ulle normalization irukku
        "cam_layer": "top_activation",
        "fine_tune": ("block7", "top_"),
        "own_norm": False,
    },
}


def build_model(name: str, weights="imagenet") -> tf.keras.Model:
    """Input: 0-255 image. Normalization model-kulla irukkuradhala mismatch varadhu."""
    cfg = BACKBONES[name]
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="xray")
    x = inp
    if cfg["own_norm"]:
        x = layers.Normalization(
            mean=[m * 255 for m in MEAN],
            variance=[(s * 255) ** 2 for s in STD],
            name="imagenet_norm",
        )(x)
    base = cfg["app"](include_top=False, weights=weights, input_tensor=x)
    y = layers.GlobalAveragePooling2D(name="gap")(base.output)
    y = layers.Dropout(0.3, name="drop")(y)
    out = layers.Dense(1, activation="sigmoid", name="tb")(y)
    return tf.keras.Model(inp, out, name=name)


def set_trainable(model: tf.keras.Model, fine_tune: bool) -> None:
    """Stage 1: head mattum. Stage 2: kadaisi blocks-um (BatchNorm frozen)."""
    prefixes = BACKBONES[model.name]["fine_tune"]
    for layer in model.layers:
        is_bn = isinstance(layer, layers.BatchNormalization)
        layer.trainable = layer.name == "tb" or (
            fine_tune and layer.name.startswith(prefixes) and not is_bn
        )