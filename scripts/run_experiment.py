"""Train and compare TWSA reconstruction models on the Godavari basin.

Usage:
    python scripts/run_experiment.py --data /path/to/data_root --out results
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twsml import features as F  # noqa: E402
from twsml import metrics as M  # noqa: E402
from twsml.data import build_dataset  # noqa: E402
from twsml.models import LSTMRegressor, TemporalTransformer, predict, set_seed, train  # noqa: E402

LOOKBACK = 12
SPLITS = {"train": ("2002-04", "2014-12"), "val": ("2015-01", "2016-12"), "test": ("2017-01", "2024-12")}


def month_idx(times, start, end):
    t = pd.DatetimeIndex(times)
    return np.where((t >= start) & (t <= pd.Timestamp(end) + pd.offsets.MonthEnd(0)))[0]


ENSEMBLE = "Ensemble (RF+LSTM+Transformer)"
CLIMATOLOGY = "Climatology (baseline)"
PERSISTENCE = "Persistence (reference)"
REFERENCE_ONLY = {PERSISTENCE}   # uses GRACE itself, so it cannot reconstruct missing or pre-2002 months


def baselines(prep):
    """Two models with no learned parameters, to show how much the drivers add.

    Climatology: each cell's mean seasonal cycle over the training months. A model that
    cannot beat it has learned nothing beyond the average monsoon.
    Persistence: last month's GRACE value. It needs an observation one month earlier, so it is
    only a reference for the test period, not a reconstruction method.
    """
    times, y, idx = prep["times"], prep["y"], prep["idx"]
    month = pd.DatetimeIndex(times).month.values
    train = idx["train"]
    clim = np.stack([np.nanmean(y[train][month[train] == m], 0) for m in range(1, 13)])
    persist = np.full_like(y, np.nan)
    persist[1:] = y[:-1]
    return {CLIMATOLOGY: clim[month - 1], PERSISTENCE: persist}


def prepare(ds):
    """Driver cube, target, split indices and standardised arrays shared by all models."""
    times = ds.time.values
    x = F.driver_cube(ds)                       # (T, C, F)
    y = F.target_matrix(ds)                     # (T, C)
    has_y = np.isfinite(y).all(1)
    idx = {k: np.intersect1d(month_idx(times, *v), np.where(has_y)[0]) for k, v in SPLITS.items()}
    scaler = F.Scaler().fit(x[idx["train"]])
    xs = np.nan_to_num(scaler.transform(x))
    y_mu, y_sd = np.nanmean(y[idx["train"]]), np.nanstd(y[idx["train"]])
    ys = (y - y_mu) / y_sd
    return dict(times=times, y=y, idx=idx, xs=xs, ys=ys, y_mu=y_mu, y_sd=y_sd)


def fit_models(prep, seed=0, verbose=True):
    """Fit all models with one random seed. Returns {model name: (T, C) prediction}."""
    times, y, idx, xs, ys = prep["times"], prep["y"], prep["idx"], prep["xs"], prep["ys"]
    y_mu, y_sd = prep["y_mu"], prep["y_sd"]
    preds = baselines(prep)

    # Tabular models on lagged drivers
    tab_all = F.lagged_table(xs, np.arange(len(times))).reshape(len(times), y.shape[1], -1)
    tr = np.concatenate([idx["train"], idx["val"]])
    x_tab = tab_all[tr].reshape(-1, tab_all.shape[-1])
    y_tab = ys[tr].ravel()
    for name, model in {
        "Ridge (baseline)": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed),
    }.items():
        model.fit(x_tab, y_tab)
        p = model.predict(tab_all.reshape(-1, tab_all.shape[-1])).reshape(len(times), -1)
        preds[name] = p * y_sd + y_mu
        if verbose:
            print("fitted", name)

    # Sequence models
    xtr, ytr, _ = F.windows(xs, ys, idx["train"], LOOKBACK)
    xva, yva, _ = F.windows(xs, ys, idx["val"], LOOKBACK)
    all_t = np.arange(LOOKBACK - 1, len(times))
    xall, _, _ = F.windows(xs, np.zeros_like(ys), all_t, LOOKBACK)
    for name, build in {"LSTM": LSTMRegressor, "Transformer": TemporalTransformer}.items():
        set_seed(seed)                          # fixes weight initialisation
        model = train(build(xs.shape[-1]), xtr, ytr, xva, yva, seed=seed)
        p = np.full((len(times), y.shape[1]), np.nan, dtype="float32")
        p[all_t] = predict(model, xall).reshape(len(all_t), -1)
        preds[name] = p * y_sd + y_mu
        if verbose:
            print("fitted", name)

    preds[ENSEMBLE] = np.nanmean(np.stack([preds["Random forest"], preds["LSTM"], preds["Transformer"]]), 0)
    return preds


def evaluate(prep, preds):
    """Test-period metrics per model. Returns (table, {model: per-cell NSE})."""
    y, te = prep["y"], prep["idx"]["test"]
    rows, cell_nse = [], {}
    for name, p in preds.items():
        obs_b, sim_b = y[te].mean(1), p[te].mean(1)
        cn = M.per_cell(M.nse, y[te], p[te])
        cell_nse[name] = cn
        rows.append({
            "model": name,
            "basin_NSE": round(M.nse(obs_b, sim_b), 3),
            "basin_RMSE_cm": round(M.rmse(obs_b, sim_b), 2),
            "basin_r": round(M.pearson_r(obs_b, sim_b), 3),
            "median_cell_NSE": round(float(np.median(cn)), 3),
            "cells_NSE_gt_0.5_pct": round(100 * float(np.mean(cn > 0.5)), 1),
        })
    return pd.DataFrame(rows), cell_nse


def main(data_root: Path, out: Path, seed: int = 0):
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    ds = build_dataset(data_root)
    prep = prepare(ds)
    times, y, idx = prep["times"], prep["y"], prep["idx"]
    print({k: len(v) for k, v in idx.items()}, "cells:", y.shape[1])

    preds = fit_models(prep, seed)
    table, cell_nse = evaluate(prep, preds)
    table.to_csv(out / "test_metrics.csv", index=False)
    print(table.to_string(index=False))

    # Figure 1: basin-mean series
    t = pd.DatetimeIndex(times)
    fig, ax = plt.subplots(figsize=(11, 4))
    ens = preds[ENSEMBLE].mean(1)
    ax.plot(t, ens, lw=1, color="#2a6fdb", label="ML ensemble reconstruction")
    ax.plot(t, np.nanmean(y, 1), lw=1.2, color="k", label="GRACE/GRACE-FO (JPL mascon)")
    ax.axvspan(pd.Timestamp(SPLITS["test"][0]), t[-1], color="0.9", zorder=0, label="test period")
    ax.set_xlim(pd.Timestamp("1960-01"), t[-1])
    ax.set_ylabel("TWSA (cm)")
    ax.set_title("Godavari basin: reconstructed terrestrial water storage anomaly")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "basin_timeseries.png", dpi=150)

    # Figure 2: per-cell NSE maps on the test period
    mask = ds["mask"].values
    names = [n for n in preds if n not in REFERENCE_ONLY]
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.6), constrained_layout=True)
    for a, name in zip(axes, names):
        grid = np.full(mask.shape, np.nan)
        grid[mask] = cell_nse[name]
        im = a.pcolormesh(ds.lon, ds.lat, grid, vmin=-0.5, vmax=1, cmap="RdYlBu")
        a.set_title(f"{name}\nmedian NSE {np.median(cell_nse[name]):.2f}", fontsize=8)
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    fig.colorbar(im, ax=axes, shrink=0.8, label="NSE (test, 2017-2024)")
    fig.savefig(out / "figures" / "nse_maps.png", dpi=150)

    # Save the reconstruction as NetCDF
    rec = np.full((len(times),) + mask.shape, np.nan, dtype="float32")
    rec[:, mask] = preds[ENSEMBLE]
    xr.Dataset({"twsa_reconstructed": (("time", "lat", "lon"), rec)},
               coords={"time": times, "lat": ds.lat, "lon": ds.lon},
               attrs={"units": "cm", "method": "mean of RF, LSTM and Transformer"}
               ).to_netcdf(out / "twsa_reconstruction_godavari.nc")
    json.dump({k: [str(times[v[0]])[:7], str(times[v[-1]])[:7], int(len(v))] for k, v in idx.items()},
              open(out / "splits.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with GRACE/, GLDAS/, Precipitation/")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=0, help="random seed for RF, LSTM and Transformer")
    a = ap.parse_args()
    main(a.data, a.out, a.seed)
