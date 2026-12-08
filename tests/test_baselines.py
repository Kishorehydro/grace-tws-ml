"""Checks on the climatology and persistence baselines in scripts/run_experiment.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from run_experiment import CLIMATOLOGY, PERSISTENCE, baselines  # noqa: E402


def _prep(n_years=4, n_cells=2, train_years=2):
    times = pd.date_range("2002-01-01", periods=12 * n_years, freq="MS").values
    month = pd.DatetimeIndex(times).month.values
    year = np.repeat(np.arange(n_years), 12)
    # seasonal cycle plus a jump of +100 after the training years
    y = np.stack([month + 10.0 * c + 100.0 * (year >= train_years) for c in range(n_cells)], 1)
    train = np.arange(12 * train_years)
    return dict(times=times, y=y.astype(float), idx={"train": train})


def test_climatology_uses_training_months_only():
    prep = _prep()
    clim = baselines(prep)[CLIMATOLOGY]
    month = pd.DatetimeIndex(prep["times"]).month.values
    expected = np.stack([month + 10.0 * c for c in range(2)], 1)
    # the +100 jump in the test years must not leak into the climatology
    np.testing.assert_allclose(clim, expected)


def test_climatology_skips_missing_training_months():
    prep = _prep()
    prep["y"][0, 0] = np.nan                     # January of year 1 missing in cell 0
    clim = baselines(prep)[CLIMATOLOGY]
    assert clim[0, 0] == 1.0                     # mean of the remaining January
    assert np.isfinite(clim).all()


def test_persistence_is_previous_month():
    prep = _prep()
    pers = baselines(prep)[PERSISTENCE]
    assert np.isnan(pers[0]).all()
    np.testing.assert_array_equal(pers[1:], prep["y"][:-1])


def test_persistence_is_nan_after_a_gap():
    prep = _prep()
    prep["y"][5] = np.nan                         # one missing month
    pers = baselines(prep)[PERSISTENCE]
    assert np.isnan(pers[6]).all()               # no observation to persist
