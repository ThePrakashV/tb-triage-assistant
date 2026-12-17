"""Ella models train aana apram: temperature, ensemble thresholds, OOD detector."""
import json

import numpy as np
import tensorflow as tf

from app import config
from app.data import load_split
from app.ensemble import combine, features, fit_ood, model_logits, ood_scores
from app.metrics import auc, fit_temperature, pick_thresholds, sigmoid


def main() -> None:
    files = sorted(config.MODELS_DIR.glob("*.keras"))
    if not files:
        raise SystemExit("models/ la .keras illa. First: python -m app.train")
    x_train, _ = load_split("train")
    x_val, y_val = load_split("val")

    entries, logits = [], []
    for f in files:
        model = tf.keras.models.load_model(f)
        L = model_logits(model, x_val)
        t = fit_temperature(L.mean(axis=1), y_val)
        entries.append({
            "file": f.name, "backbone": model.name, "temperature": t,
            "val_auc": auc(y_val, sigmoid(L.mean(axis=1))),
        })
        logits.append(L)
        print(f"{f.name}: val AUC={entries[-1]['val_auc']:.3f}, T={t:.2f}")

    prob, _, _ = combine(np.stack(logits, axis=1), np.array([e["temperature"] for e in entries]))
    low, high = pick_thresholds(y_val, prob, config.TARGET_SENSITIVITY, config.TARGET_SPECIFICITY)

    first = tf.keras.models.load_model(files[0])
    feat = tf.keras.Model(first.input, first.get_layer("gap").output)
    ood = fit_ood(features(feat, x_train))
    maha, resid = ood_scores(ood, features(feat, x_val))
    np.savez(config.OOD_FILE, **ood)

    meta = {
        "models": entries,
        "low": low,
        "high": high,
        "val_auc_ensemble": auc(y_val, prob),
        "uncertainty_std": config.UNCERTAINTY_STD,
        "ood_maha": float(np.percentile(maha, 99) * 1.25),
        "ood_resid": float(np.percentile(resid, 99) * 1.25),
    }
    config.ENSEMBLE.write_text(json.dumps(meta, indent=2))
    print(f"Ensemble val AUC={meta['val_auc_ensemble']:.3f} low={low:.3f} high={high:.3f}")


if __name__ == "__main__":
    main()