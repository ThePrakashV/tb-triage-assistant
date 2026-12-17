import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype="float64")))


def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def auc(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def report(y, p, threshold: float) -> dict:
    y, pred = np.asarray(y), np.asarray(p) >= threshold
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    return {
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def pick_thresholds(y, p, target_sens: float, target_spec: float):
    """Validation data-la irundhu low/high cut-off. Test data thoda koodadhu."""
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    low = float(pos[int(np.floor((1 - target_sens) * len(pos) + 1e-9))])
    k = int(np.ceil(target_spec * len(neg) - 1e-9)) - 1
    high = float(np.nextafter(neg[k], np.inf))
    return min(low, high), max(low, high)


def fit_temperature(z, y) -> float:
    """Temperature scaling: score-a real probability maadhiri calibrate pannum."""
    z, y = np.asarray(z), np.asarray(y)
    best_t, best_nll = 1.0, np.inf
    for t in np.geomspace(0.2, 10, 300):
        s = np.clip(sigmoid(z / t), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(s) + (1 - y) * np.log(1 - s))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def bootstrap_ci(y, p, fn, n: int = 1000, seed: int = 0) -> list:
    """95% confidence interval. Chinna test set-la idhu romba mukkiyam."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            vals.append(fn(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def roc_curve(y, p):
    y, p = np.asarray(y), np.asarray(p)
    thr = np.r_[np.inf, np.sort(np.unique(p))[::-1]]
    tpr = [((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) for t in thr]
    fpr = [((p >= t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in thr]
    return np.array(fpr), np.array(tpr)


def band(prob: float, low: float, high: float) -> str:
    if prob >= high:
        return "TB suspected"
    if prob >= low:
        return "Needs doctor review"
    return "Low TB likelihood"