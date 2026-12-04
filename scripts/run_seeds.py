"""Repeat the model comparison over several random seeds.

One seed can rank the models by chance: the LSTM and Transformer start from random weights and
see mini-batches in random order, and the random forest bootstraps its training rows. This
script refits every model with each seed and reports the mean, standard deviation and range of
the test metrics, plus how often each model ranks first on basin NSE.

Usage:
    python scripts/run_seeds.py --data /path/to/data_root --seeds 10 --out results
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_experiment import REFERENCE_ONLY, evaluate, fit_models, prepare  # noqa: E402
from twsml.data import build_dataset  # noqa: E402

METRICS = ["basin_NSE", "basin_RMSE_cm", "basin_r", "median_cell_NSE", "cells_NSE_gt_0.5_pct"]


def main(data_root: Path, out: Path, n_seeds: int):
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    prep = prepare(build_dataset(data_root))

    runs = []
    for seed in range(n_seeds):
        t0 = time.time()
        table, _ = evaluate(prep, fit_models(prep, seed, verbose=False))
        table.insert(0, "seed", seed)
        runs.append(table)
        cand = table[~table.model.isin(REFERENCE_ONLY)]
        best = cand.loc[cand.basin_NSE.idxmax(), "model"]
        print(f"seed {seed}: best basin NSE = {best} ({time.time() - t0:.0f} s)")
    runs = pd.concat(runs, ignore_index=True)
    runs.to_csv(out / "seed_runs.csv", index=False)
    summarise(runs, out, n_seeds)


def summarise(runs: pd.DataFrame, out: Path, n_seeds: int):
    """Mean, sd and range per model, how often each ranks first, and the seed-spread figure.

    Reference-only models (persistence) are summarised but excluded from the ranking.
    """
    order = list(dict.fromkeys(runs.model))
    g = runs.groupby("model", sort=False)[METRICS]
    summary = pd.concat({"mean": g.mean(), "sd": g.std(ddof=1), "min": g.min(), "max": g.max()}, axis=1)
    summary.columns = [f"{m}_{s}" for s, m in summary.columns]
    ranked = runs[~runs.model.isin(REFERENCE_ONLY)]
    winners = ranked.loc[ranked.groupby("seed").basin_NSE.idxmax(), "model"].value_counts()
    summary["seeds_ranked_first_basin_NSE"] = winners.reindex(summary.index).fillna(0).astype(int)
    summary = summary.loc[order].round(3)
    summary.to_csv(out / "seed_summary.csv")
    print(summary[[c for c in summary.columns if c.startswith(("basin_NSE", "median_cell", "seeds_"))]]
          .to_string())

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, m in enumerate(order):
        v = runs.loc[runs.model == m, "basin_NSE"].values
        ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)),
                   s=14, color="#2a6fdb", alpha=0.7)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color="k", lw=2)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Basin NSE, test 2017-2024 (dots: seeds, bar: mean)")
    ax.set_title(f"Model skill across {n_seeds} random seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures" / "seed_spread.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with GRACE/, GLDAS/, Precipitation/")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    main(a.data, a.out, a.seeds)
