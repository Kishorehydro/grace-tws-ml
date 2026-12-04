import numpy as np


def nse(obs, sim):
    obs, sim = np.asarray(obs), np.asarray(sim)
    ok = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[ok].astype("float64"), sim[ok].astype("float64")
    return float(1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2))


def rmse(obs, sim):
    ok = np.isfinite(obs) & np.isfinite(sim)
    return float(np.sqrt(np.mean((obs[ok] - sim[ok]) ** 2)))


def pearson_r(obs, sim):
    ok = np.isfinite(obs) & np.isfinite(sim)
    return float(np.corrcoef(obs[ok], sim[ok])[0, 1])


def per_cell(fn, obs, sim):
    """Apply a metric to each column (grid cell) of (time, cell) arrays."""
    return np.array([fn(obs[:, c], sim[:, c]) for c in range(obs.shape[1])])
