import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app import config
from app.data import load_folder, load_split
from app.ensemble import Ensemble
from app.metrics import auc, bootstrap_ci, report, roc_curve


def score_set(ens, x, y, cuts) -> tuple:
    prob, spread, per_model = ens.scores(x)
    result = {
        "images": len(y),
        "tb_images": int(y.sum()),
        "roc_auc": auc(y, prob),
        "roc_auc_95ci": bootstrap_ci(y, prob, auc),
        "per_model_auc": {
            m["backbone"]: auc(y, per_model[:, i]) for i, m in enumerate(ens.meta["models"])
        },
        "flagged_uncertain": int((spread > ens.meta["uncertainty_std"]).sum()),
    }
    for name in ("low", "high"):
        t = cuts[name]
        r = report(y, prob, t)
        r["sensitivity_95ci"] = bootstrap_ci(y, prob, lambda a, b: report(a, b, t)["sensitivity"])
        r["specificity_95ci"] = bootstrap_ci(y, prob, lambda a, b: report(a, b, t)["specificity"])
        result[f"at_{name}_threshold"] = r
    return result, prob


def main() -> None:
    ens = Ensemble()
    cuts = {"low": ens.meta["low"], "high": ens.meta["high"]}
    sets = {"internal_test (Shenzhen)": load_split("test")}
    x_ext, y_ext = load_folder(config.EXTERNAL_DIR)
    if x_ext is not None:
        sets["external_test (Montgomery)"] = (x_ext, y_ext)

    out = {}
    plt.figure(figsize=(5, 5))
    for name, (x, y) in sets.items():
        out[name], prob = score_set(ens, x, y, cuts)
        fpr, tpr = roc_curve(y, prob)
        plt.plot(fpr, tpr, label=f"{name} AUC={out[name]['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("Sensitivity")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(config.MODELS_DIR / "roc.png", dpi=120)

    (config.MODELS_DIR / "test_report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()