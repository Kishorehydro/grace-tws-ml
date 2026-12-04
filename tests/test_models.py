"""Model shape and reproducibility checks on random data."""
import sys
from pathlib import Path

import numpy as np

torch = __import__("pytest").importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twsml.models import LSTMRegressor, TemporalTransformer, predict, set_seed, train  # noqa: E402


def _data(n=256, L=12, f=11, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, L, f)).astype("float32")
    y = (x[:, -1, 0] + 0.1 * rng.normal(size=n)).astype("float32")
    return x, y


def test_output_shapes():
    x, _ = _data(n=8)
    for cls in (LSTMRegressor, TemporalTransformer):
        assert predict(cls(x.shape[-1]), x).shape == (8,)


def _fit(cls, seed):
    x, y = _data()
    set_seed(seed)
    m = train(cls(x.shape[-1]), x[:200], y[:200], x[200:], y[200:], epochs=3, seed=seed)
    return predict(m, x[200:])


def test_same_seed_gives_same_predictions():
    for cls in (LSTMRegressor, TemporalTransformer):
        assert np.allclose(_fit(cls, 1), _fit(cls, 1), atol=1e-6)


def test_different_seed_gives_different_predictions():
    assert not np.allclose(_fit(LSTMRegressor, 1), _fit(LSTMRegressor, 2))


def test_training_learns_signal():
    x, y = _data(n=600)
    set_seed(0)
    m = train(LSTMRegressor(x.shape[-1]), x[:500], y[:500], x[500:], y[500:], epochs=30, batch=32)
    p = predict(m, x[500:])
    assert np.corrcoef(p, y[500:])[0, 1] > 0.8
