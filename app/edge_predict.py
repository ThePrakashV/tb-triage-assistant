"""Pi-la offline prediction: python -m app.edge_predict xray.png
Pi-la: pip install tflite-runtime opencv-python-headless pillow numpy"""
import json
import sys

import numpy as np
from PIL import Image

from app import config
from app.metrics import band, logit, sigmoid
from app.preprocess import load_gray, to_array, tta_views

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter


def run(path: str) -> dict:
    meta = json.loads(config.ENSEMBLE.read_text())
    views = tta_views(to_array(load_gray(Image.open(path)))).astype("float32")
    per_model = {}
    for m in meta["models"]:
        it = Interpreter(model_path=str(config.MODELS_DIR / m["file"].replace(".keras", ".tflite")))
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        ps = []
        for v in views:
            it.set_tensor(i["index"], v[None])
            it.invoke()
            ps.append(float(it.get_tensor(o["index"]).ravel()[0]))
        per_model[m["backbone"]] = float(sigmoid(logit(ps).mean() / m["temperature"]))
    prob = float(np.mean(list(per_model.values())))
    return {"tb_score": prob, "result": band(prob, meta["low"], meta["high"]), "per_model": per_model}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2))