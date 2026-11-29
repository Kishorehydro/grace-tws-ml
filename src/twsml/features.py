"""Turn gridded monthly fields into per-cell samples for tabular and sequence models."""
import numpy as np
import xarray as xr

from .data import GLDAS_VARS

DRIVERS = GLDAS_VARS + ["era5_precip"]


def driver_cube(ds: xr.Dataset) -> np.ndarray:
    """Array (time, cell, feature) of drivers plus seasonal encoding, for masked cells only."""
    mask = ds["mask"].values.ravel()
    feats = [ds[v].values.reshape(ds.sizes["time"], -1)[:, mask] for v in DRIVERS]
    month = ds["time"].dt.month.values
    n_cells = int(mask.sum())
    feats.append(np.repeat(np.sin(2 * np.pi * month / 12)[:, None], n_cells, 1))
    feats.append(np.repeat(np.cos(2 * np.pi * month / 12)[:, None], n_cells, 1))
    return np.stack(feats, axis=-1).astype("float32")


def target_matrix(ds: xr.Dataset) -> np.ndarray:
    mask = ds["mask"].values.ravel()
    return ds["twsa"].values.reshape(ds.sizes["time"], -1)[:, mask].astype("float32")


class Scaler:
    """Per-feature standardisation fitted on training months only."""

    def fit(self, x: np.ndarray) -> "Scaler":
        flat = x.reshape(-1, x.shape[-1])
        self.mean = np.nanmean(flat, 0)
        self.std = np.nanstd(flat, 0) + 1e-6
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def windows(x: np.ndarray, y: np.ndarray, t_idx: np.ndarray, lookback: int):
    """Sequence samples: for each (month t, cell c) take drivers t-lookback+1..t."""
    xs, ys, keys = [], [], []
    for t in t_idx:
        if t < lookback - 1:
            continue
        seq = x[t - lookback + 1 : t + 1]          # (L, cell, F)
        xs.append(np.transpose(seq, (1, 0, 2)))    # (cell, L, F)
        ys.append(y[t])
        keys.append(np.full(y.shape[1], t))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(keys)


def lagged_table(x: np.ndarray, t_idx: np.ndarray, lags=(0, 1, 2, 3, 6, 12)):
    """Tabular samples for tree models: drivers at several lags, flattened."""
    rows = []
    for t in t_idx:
        rows.append(np.concatenate([x[max(t - lag, 0)] for lag in lags], axis=-1))
    return np.concatenate(rows)
