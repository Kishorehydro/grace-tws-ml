"""Fast checks on metrics, feature construction and model shapes. No data download needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twsml import features as F  # noqa: E402
from twsml import metrics as M  # noqa: E402


def test_nse_perfect_and_mean_forecast():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert M.nse(obs, obs) == pytest.approx(1.0)
    assert M.nse(obs, np.full(4, obs.mean())) == pytest.approx(0.0)


def test_nse_returns_python_float_and_ignores_nan():
    obs = np.array([1.0, np.nan, 3.0, 4.0], dtype="float32")
    sim = np.array([1.0, 2.0, 3.0, np.nan], dtype="float32")
    v = M.nse(obs, sim)
    assert type(v) is float
    assert v == pytest.approx(1.0)


def test_rmse_and_r():
    obs = np.array([0.0, 1.0, 2.0])
    assert M.rmse(obs, obs + 2) == pytest.approx(2.0)
    assert M.pearson_r(obs, 3 * obs + 1) == pytest.approx(1.0)


def test_per_cell_applies_metric_per_column():
    obs = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    sim = np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 2.0]])
    out = M.per_cell(M.nse, obs, sim)
    assert out == pytest.approx([1.0, 0.0])


def test_scaler_uses_training_statistics():
    x = np.arange(24, dtype="float32").reshape(4, 3, 2)
    sc = F.Scaler().fit(x[:2])
    z = sc.transform(x[:2]).reshape(-1, 2)
    assert np.allclose(z.mean(0), 0, atol=1e-5)
    assert np.allclose(z.std(0), 1, atol=1e-3)


def test_windows_have_no_future_months():
    T, C, Fn, L = 20, 3, 2, 12
    x = np.arange(T, dtype="float32")[:, None, None] * np.ones((T, C, Fn), dtype="float32")
    y = np.arange(T, dtype="float32")[:, None] * np.ones((T, C), dtype="float32")
    xs, ys, keys = F.windows(x, y, np.arange(T), L)
    assert xs.shape == ((T - L + 1) * C, L, Fn)
    # the last time step of every window is the target month; nothing after it is used
    assert np.array_equal(xs[:, -1, 0], ys)
    assert np.all(xs[:, :, 0].max(1) == keys)


def test_lagged_table_shape_and_lag_values():
    T, C, Fn = 15, 2, 1
    x = np.arange(T, dtype="float32")[:, None, None] * np.ones((T, C, Fn), dtype="float32")
    tab = F.lagged_table(x, np.array([14]), lags=(0, 1, 12))
    assert tab.shape == (C, 3)
    assert np.array_equal(tab[0], [14, 13, 2])
