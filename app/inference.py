import io
import threading

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from app import config
from app.ensemble import Ensemble, ood_scores
from app.metrics import band
from app.model import BACKBONES
from app.preprocess import to_array


class NotChestXray(Exception):
    pass


def grad_cam(grad_model, x: np.ndarray) -> np.ndarray:
    inp = tf.convert_to_tensor(x[None].astype("float32"))
    with tf.GradientTape() as tape:
        feats, out = grad_model(inp, training=False)
        p = tf.clip_by_value(out[:, 0], 1e-6, 1 - 1e-6)
        z = tf.math.log(p / (1 - p))   # sigmoid saturate aanalum gradient varum
    grads = tape.gradient(z, feats)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * feats, axis=-1))[0].numpy()
    cam = cv2.resize(cam, (x.shape[1], x.shape[0]))
    return cam / cam.max() if cam.max() > 0 else cam


class Predictor:
    def __init__(self):
        self.ens = Ensemble()
        self.meta = self.ens.meta
        self.lock = threading.Lock()
        self.grad_models = [
            tf.keras.Model(m.input, [m.get_layer(BACKBONES[m.name]["cam_layer"]).output, m.output])
            for m in self.ens.models
        ]
        first = self.ens.models[0]
        self.feat = tf.keras.Model(first.input, first.get_layer("gap").output)
        self.ood = dict(np.load(config.OOD_FILE))

    def predict(self, gray: np.ndarray) -> dict:
        x = to_array(gray)
        with self.lock:
            f = self.feat(x[None].astype("float32"), training=False).numpy()
            maha, resid = ood_scores(self.ood, f)
            if maha[0] > self.meta["ood_maha"] or resid[0] > self.meta["ood_resid"]:
                raise NotChestXray()
            prob, spread, per_model = self.ens.scores(x[None])
            cam = np.mean([grad_cam(g, x) for g in self.grad_models], axis=0)

        prob, spread = float(prob[0]), float(spread[0])
        result = band(prob, self.meta["low"], self.meta["high"])
        reasons = []
        if spread > self.meta["uncertainty_std"]:
            reasons.append("Models / TTA views ottu pogala (high uncertainty)")
            if result == "Low TB likelihood":
                result = "Needs doctor review"
        return {
            "tb_score": prob,
            "uncertainty": spread,
            "result": result,
            "reasons": reasons,
            "per_model": {
                m["backbone"]: float(per_model[0, i]) for i, m in enumerate(self.meta["models"])
            },
            "heatmap_png": overlay(gray, cam),
        }


def overlay(gray: np.ndarray, cam: np.ndarray) -> bytes:
    """Padding cut panni, heatmap-a original aspect ratio-la podum."""
    h, w = gray.shape
    scale = min(1.0, 800 / max(h, w))
    h, w = max(int(h * scale), 1), max(int(w * scale), 1)
    base = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    side = max(h, w)
    cam = cv2.resize(cam.astype("float32"), (side, side))
    top, left = (side - h) // 2, (side - w) // 2
    cam = cam[top:top + h, left:left + w]
    color = cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET)[:, :, ::-1]
    alpha = (cam * 0.5)[..., None]
    mixed = np.repeat(base[..., None], 3, axis=2) * (1 - alpha) + color * alpha
    buf = io.BytesIO()
    Image.fromarray(mixed.astype("uint8")).save(buf, format="PNG")
    return buf.getvalue()