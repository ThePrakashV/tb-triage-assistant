import csv

import numpy as np
from PIL import Image

from app import config
from app.preprocess import load_gray, to_array


def _load(paths):
    return np.stack([to_array(load_gray(Image.open(p))) for p in paths])


def load_split(split: str):
    """Preprocess oru dhadava mattum; adutha run-la cache-la irundhu."""
    cache = config.MANIFEST.parent / f"cache_{split}.npz"
    if cache.exists() and cache.stat().st_mtime > config.MANIFEST.stat().st_mtime:
        d = np.load(cache)
        return d["x"], d["y"]
    with open(config.MANIFEST, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    x = _load([config.ROOT / r["path"] for r in rows])
    y = np.array([int(r["label"]) for r in rows], dtype="float32")
    np.savez(cache, x=x, y=y)
    return x, y


def load_folder(folder):
    """External test set (filename-la _0 / _1 label)."""
    paths = sorted(folder.glob("*_[01].png"))
    if not paths:
        return None, None
    y = np.array([int(p.stem[-1]) for p in paths], dtype="float32")
    return _load(paths), y