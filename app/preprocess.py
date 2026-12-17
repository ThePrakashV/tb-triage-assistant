"""Training, server, edge ellathukkum ORE preprocessing."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config import IMG_SIZE

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def load_gray(img: Image.Image) -> np.ndarray:
    """Endha format-um (16-bit X-ray kooda) -> uint8 grayscale."""
    img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I") or img.mode == "F":
        arr = np.asarray(img, dtype="float32")
        lo, hi = np.percentile(arr, (0.5, 99.5))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        return arr.astype("uint8")
    return np.asarray(img.convert("L"))


def to_array(gray: np.ndarray) -> np.ndarray:
    """Aspect ratio maathaama pad -> 224 -> CLAHE contrast -> 3 channel uint8."""
    square = ImageOps.pad(Image.fromarray(gray), (IMG_SIZE, IMG_SIZE), color=0)
    eq = _CLAHE.apply(np.asarray(square))
    return np.repeat(eq[:, :, None], 3, axis=2)


def tta_views(x: np.ndarray) -> np.ndarray:
    """Test-time augmentation: original, 8% zoom, konjam dark."""
    s = x.shape[0]
    m = int(s * 0.04)
    zoom = cv2.resize(x[m:s - m, m:s - m], (s, s), interpolation=cv2.INTER_LINEAR)
    lut = (np.linspace(0, 1, 256) ** 1.15 * 255).astype("uint8")
    return np.stack([x, zoom, cv2.LUT(x, lut)])