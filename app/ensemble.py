import json

import numpy as np
import tensorflow as tf

from app import config
from app.metrics import logit, sigmoid
from app.preprocess import tta_views


def model_logits(model, x, chunk: int = 16) -> np.ndarray:
    """x: (n,224,224,3) uint8 -> (n, views) logits."""
    out = []
    for i in range(0, len(x), chunk):
        views = np.stack([tta_views(img) for img in x[i:i + chunk]])
        n, v = views.shape[:2]
        flat = views.reshape((n * v,) + views.shape[2:]).astype("float32")
        p = model(flat, training=False).numpy().ravel()
        out.append(logit(p).reshape(n, v))
    return np.concatenate(out)


def combine(L: np.ndarray, temps: np.ndarray):
    """L: (n, models, views). Returns ensemble prob, spread, per-model prob."""
    per_model = sigmoid(L.mean(axis=2) / temps[None, :])
    prob = per_model.mean(axis=1)
    spread = sigmoid(L / temps[None, :, None]).reshape(len(L), -1).std(axis=1)
    return prob, spread, per_model


def features(feat_model, x, chunk: int = 32) -> np.ndarray:
    return np.concatenate([
        feat_model(x[i:i + chunk].astype("float32"), training=False).numpy()
        for i in range(0, len(x), chunk)
    ])


def fit_ood(f: np.ndarray, k: int = 32) -> dict:
    """Training X-ray features-oda PCA 'shape'. Idhuku romba dhooram = X-ray illa."""
    mean = f.mean(axis=0)
    _, s, vt = np.linalg.svd(f - mean, full_matrices=False)
    k = min(k, len(f) - 1)
    return {"mean": mean, "comps": vt[:k], "var": s[:k] ** 2 / (len(f) - 1) + 1e-6}


def ood_scores(ood: dict, f: np.ndarray):
    c = f - ood["mean"]
    proj = c @ ood["comps"].T
    maha = np.sqrt((proj ** 2 / ood["var"]).mean(axis=1))
    resid = np.linalg.norm(c - proj @ ood["comps"], axis=1)
    return maha, resid


class Ensemble:
    def __init__(self):
        self.meta = json.loads(config.ENSEMBLE.read_text())
        self.models = [
            tf.keras.models.load_model(config.MODELS_DIR / m["file"]) for m in self.meta["models"]
        ]
        self.temps = np.array([m["temperature"] for m in self.meta["models"]])

    def scores(self, x):
        L = np.stack([model_logits(m, x) for m in self.models], axis=1)
        return combine(L, self.temps)