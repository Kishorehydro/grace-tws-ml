"""Reproduce every number and figure in the README with one command.

Downloads the Godavari input grids (about 18 MB), runs the seed-0 experiment, then repeats the
comparison over 10 seeds. Takes about 15-20 minutes on a laptop CPU.

Usage:
    python scripts/reproduce.py              # data in ./data, results in ./results
    python scripts/reproduce.py --seeds 3    # quicker check
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_data  # noqa: E402
import run_experiment  # noqa: E402
import run_seeds  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    download_data.download(a.data)
    run_experiment.main(a.data, a.out, seed=0)
    run_seeds.main(a.data, a.out, a.seeds)
