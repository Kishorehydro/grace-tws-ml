import numpy as np

from twsml.features import Scaler, lagged_table, windows


def _toy(n_time=24, n_cell=3, n_feat=2):
    x = np.arange(n_time * n_cell * n_feat, dtype="float32").reshape(n_time, n_cell, n_feat)
    y = np.arange(n_time * n_cell, dtype="float32").reshape(n_time, n_cell)
    return x, y


def test_windows_shapes_and_alignment():
    x, y = _toy()
    xs, ys, keys = windows(x, y, np.arange(24), lookback=12)
    # months 0..10 lack a full 12-month history and are skipped
    assert xs.shape == (13 * 3, 12, 2)
    assert ys.shape == (13 * 3,)
    # the last step of each window is month t, and the target is from month t
    assert np.array_equal(xs[0, -1], x[11, 0])
    assert np.array_equal(xs[0, 0], x[0, 0])
    assert ys[0] == y[11, 0]
    assert keys[0] == 11


def test_windows_never_look_ahead():
    x, y = _toy()
    xs, _, keys = windows(x, y, np.array([15]), lookback=12)
    assert keys.tolist() == [15, 15, 15]
    assert np.array_equal(xs[:, -1], x[15])  # nothing later than month 15


def test_lagged_table_columns():
    x, _ = _toy()
    lags = (0, 1, 12)
    tab = lagged_table(x, np.array([12]), lags=lags)
    assert tab.shape == (3, 2 * len(lags))
    assert np.array_equal(tab[:, 0:2], x[12])
    assert np.array_equal(tab[:, 2:4], x[11])
    assert np.array_equal(tab[:, 4:6], x[0])


def test_scaler_uses_training_statistics():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(100, 4, 3))
    test = rng.normal(50.0, 2.0, size=(10, 4, 3))
    sc = Scaler().fit(train)
    z = sc.transform(train).reshape(-1, 3)
    assert np.allclose(z.mean(0), 0.0, atol=1e-6)
    assert np.allclose(z.std(0), 1.0, atol=1e-3)
    # test data is scaled with training stats, so its shift stays visible
    assert sc.transform(test).mean() > 10


def test_scaler_ignores_nan():
    x = np.array([[[1.0]], [[np.nan]], [[3.0]]])
    sc = Scaler().fit(x)
    assert sc.mean == np.array([2.0])
