import numpy as np
import pytest

from twsml.metrics import nse, pearson_r, per_cell, rmse


def test_perfect_prediction():
    obs = np.array([1.0, 3.0, 2.0, 5.0])
    assert nse(obs, obs) == pytest.approx(1.0)
    assert rmse(obs, obs) == pytest.approx(0.0)
    assert pearson_r(obs, obs) == pytest.approx(1.0)


def test_mean_prediction_has_zero_nse():
    obs = np.array([1.0, 3.0, 2.0, 6.0])
    sim = np.full_like(obs, obs.mean())
    assert nse(obs, sim) == pytest.approx(0.0)


def test_known_values():
    obs = np.array([0.0, 2.0, 4.0])
    sim = np.array([1.0, 2.0, 3.0])
    # SSE = 2, variance term = 8  ->  NSE = 1 - 2/8
    assert nse(obs, sim) == pytest.approx(0.75)
    assert rmse(obs, sim) == pytest.approx(np.sqrt(2 / 3))


def test_nan_months_are_ignored():
    # GRACE has missing months; metrics must skip them, not return NaN.
    obs = np.array([0.0, np.nan, 2.0, 4.0])
    sim = np.array([1.0, 5.0, 2.0, np.nan])
    assert rmse(obs, sim) == pytest.approx(np.sqrt(0.5))
    assert np.isfinite(nse(obs, sim))


def test_per_cell_applies_metric_by_column():
    obs = np.array([[0.0, 1.0], [2.0, 2.0], [4.0, 3.0]])
    sim = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    out = per_cell(nse, obs, sim)
    assert out.shape == (2,)
    assert out == pytest.approx([0.75, 1.0])
