import numpy as np

from app.metrics import auc, band, fit_temperature, pick_thresholds, report, sigmoid
from app.preprocess import to_array, tta_views


def test_thresholds_hit_targets():
    rng = np.random.default_rng(0)
    for n in (20, 49, 101):
        y = np.r_[np.ones(n), np.zeros(n)].astype(int)
        p = np.r_[rng.beta(4, 2, n), rng.beta(2, 4, n)]
        low, high = pick_thresholds(y, p, 0.9, 0.9)
        assert low <= high
        assert report(y, p, low)["sensitivity"] >= 0.9
        assert report(y, p, high)["specificity"] >= 0.9


def test_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_temperature_shrinks_overconfidence():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    z = (y * 2 - 1) * 1.0 + rng.normal(0, 1, 400)
    assert fit_temperature(z * 5, y) > 2


def test_band():
    assert band(0.9, 0.3, 0.7) == "TB suspected"
    assert band(0.5, 0.3, 0.7) == "Needs doctor review"
    assert band(0.1, 0.3, 0.7) == "Low TB likelihood"
    assert abs(sigmoid(0) - 0.5) < 1e-9


def test_preprocess_shapes():
    gray = (np.random.default_rng(2).random((300, 200)) * 255).astype("uint8")
    x = to_array(gray)
    assert x.shape == (224, 224, 3) and x.dtype == np.uint8
    assert tta_views(x).shape == (3, 224, 224, 3)