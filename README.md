# Reconstructing GRACE water storage with machine learning (Godavari basin)

[![tests](https://github.com/Kishorehydro/grace-tws-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/Kishorehydro/grace-tws-ml/actions/workflows/tests.yml)

The GRACE and GRACE-FO satellites have measured terrestrial water storage anomalies (TWSA) only since April 2002, with an 11-month gap in 2017–2018. This project trains models that predict monthly TWSA from land-surface and climate drivers. The models then reconstruct storage on a 0.5° grid back to 1948, and the code compares a linear baseline, a random forest, an LSTM and a Transformer encoder on a held-out period.

It is a compact Python version of the approach in my Journal of Geodesy paper ([doi:10.1007/s00190-026-02098-x](https://doi.org/10.1007/s00190-026-02098-x)). The paper reconstructs global gridded TWSA for 1980–2024. This repository applies the same idea to one basin, so the whole pipeline runs on a laptop in about a minute.

![Basin-mean reconstruction](results/figures/basin_timeseries.png)

## Data

| Input | Source | Grid / period |
|---|---|---|
| Target: TWSA (cm) | JPL RL06.3 mascons, GRACE + GRACE-FO | 0.5°, 2002-04 to 2025-01 |
| Soil moisture, SWE, rainfall, evaporation, air temperature, humidity, surface and subsurface runoff | GLDAS Noah | 0.5° (JPL grid), 1948–2024 |
| Monthly precipitation | ERA5 | 0.25° averaged to 0.5°, 1940–2025 |

There are 106 grid cells inside the basin. `scripts/download_data.py` fetches the basin subsets.

## Method

- **Features:** 9 driver variables plus a sin/cos encoding of the calendar month. Each feature is standardised with statistics from the training months only.
- **Tabular models** (ridge regression, random forest) take each driver at lags of 0, 1, 2, 3, 6 and 12 months.
- **Sequence models** take a 12-month window of drivers and predict TWSA in the last month:
  - LSTM: 2 layers, 64 units.
  - Transformer encoder: 2 layers, 4 heads, d_model 64, sinusoidal positional encoding.
  - Both are trained with Adam and stop early on validation MSE.
- **Ensemble:** the mean of the random forest, LSTM and Transformer.
- **Time-based split** (no random shuffling, so no future information leaks into training):

  | Split | Period | Months with GRACE data |
  |---|---|---|
  | Train | 2002-04 to 2014-12 | 139 |
  | Validation | 2015 to 2016 | 17 |
  | Test | 2017 to 2024 | 82 (mostly GRACE-FO) |

## Results (test period, 2017–2024)

Every model was refitted with 10 random seeds (`scripts/run_seeds.py`). The table gives the mean over seeds; the baselines and ridge regression have no randomness, so their spread is zero. Per-seed numbers are in `results/seed_runs.csv`.

| Model | Basin NSE, mean ± sd (range) | Basin RMSE (cm) | Basin r | Median cell NSE | Cells with NSE > 0.5 | Seeds ranked first |
|---|---|---|---|---|---|---|
| Climatology (baseline) | 0.45 | 11.9 | 0.89 | 0.53 | 51% | 0 |
| Ridge (baseline) | 0.68 ± 0.00 | 9.1 | 0.94 | 0.56 | 52% | 2 |
| Random forest | 0.61 ± 0.00 | 10.0 | 0.93 | 0.51 | 51% | 0 |
| LSTM | 0.66 ± 0.02 (0.61–0.69) | 9.3 | 0.95 | 0.56 | 55% | 1 |
| Transformer | **0.72 ± 0.04** (0.66–0.77) | **8.5** | **0.96** | **0.61** | 59% | **7** |
| Ensemble | 0.67 ± 0.02 (0.65–0.69) | 9.2 | 0.95 | 0.58 | 55% | 0 |
| *Persistence (reference)* | *0.70* | *8.7* | *0.85* | *0.62* | *100%* | – |

**Baselines.** Climatology predicts each cell's mean seasonal cycle from the training years. Persistence predicts last month's GRACE value; it needs an observation one month earlier, so it is scored only on test months that follow an observed month and is left out of the ranking. It cannot fill gaps or reconstruct pre-2002 storage, which is the purpose of the other models.

![Basin NSE for each seed](results/figures/seed_spread.png)

The basin time series, the NSE maps and the NetCDF reconstruction come from a single run with seed 0 (`results/test_metrics.csv`).

![Per-cell NSE on the test period](results/figures/nse_maps.png)

**What the numbers show**
- Every learned model beats climatology by a wide margin (basin NSE 0.61–0.72 against 0.45), so the drivers carry information beyond the average monsoon cycle.
- One-month persistence (0.70) scores about as well as the best models on basin NSE but has lower correlation (r 0.85 against 0.93–0.96 for the learned models), because it lags every turning point by a month. Storage is strongly autocorrelated, so beating persistence is the harder test; only the Transformer does so on average, and not on every seed.
- The Transformer has the best mean skill and ranks first on 7 of 10 seeds. Its spread is also the largest: basin NSE runs from 0.66 to 0.77 depending on the seed, so a single run can put it above or below ridge regression.
- The LSTM does not beat the ridge baseline on average (0.66 against 0.68 basin NSE). An earlier single-run version of this table showed LSTM 0.71 and Transformer 0.74; those were favourable seeds.
- All models capture the timing of the monsoon cycle (r ≈ 0.95). They underestimate the larger seasonal amplitudes that GRACE-FO records after 2019, which lowers NSE more than r.
- Skill is lowest in a band across the western and central basin. One possible cause is groundwater abstraction, which none of the inputs represent. I have not tested this.

## Limitations

- **No human water use:** none of the inputs represent groundwater pumping or reservoir operation. Trends driven by abstraction cannot be reproduced.
- **Short record:** one basin and about 13 years of training data. The neural models vary by ±0.02–0.04 basin NSE between seeds, which is as large as the gap between them and the linear baseline.
- **Unverified pre-2002 output:** the reconstruction before 2002 has no GRACE data to check against. It should be compared with independent reconstructions (e.g. Humphrey & Gudmundsson 2019) and with groundwater wells.

## Run it

Tested with Python 3.11 (the CI version). With conda:

```bash
conda env create -f environment.yml && conda activate grace-tws-ml
python scripts/reproduce.py          # downloads data (~18 MB), reruns everything; ~15–20 min on a laptop CPU
```

Or step by step with pip:

```bash
pip install -r requirements.txt
python scripts/download_data.py data
python scripts/run_experiment.py --data data --out results           # one run, seed 0
python scripts/run_seeds.py --data data --seeds 10 --out results      # about 1 minute per seed on a laptop CPU
pytest -q                                                             # unit tests, no data needed
```

Outputs:
- `results/test_metrics.csv`
- `results/seed_runs.csv`, `results/seed_summary.csv`
- the three figures
- `results/twsa_reconstruction_godavari.nc`: the 1948–2024 ensemble reconstruction

## Layout

```
src/twsml/data.py       load and align GRACE, GLDAS, ERA5 on a monthly 0.5° grid
src/twsml/features.py   per-cell lagged tables and 12-month sequence windows
src/twsml/models.py     LSTM and Transformer regressors, training loop with early stopping
src/twsml/metrics.py    NSE, RMSE, Pearson r, per-cell metrics
scripts/run_experiment.py  end-to-end training, evaluation and figures for one seed
scripts/run_seeds.py       repeats the comparison over several seeds and summarises the spread
scripts/reproduce.py       one command: download data, run seed 0, run 10 seeds
tests/                     unit tests for metrics, features (no look-ahead) and seeded training
```

## Related

- [TWS100](https://github.com/Kishorehydro/TWS100): a MATLAB GUI for century-scale TWS reconstruction, comparison and SHAP sensitivity analysis.

## Citation

If you use this code, please cite it with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button). The global ensemble reconstruction that motivated this work is described in:

Anjaneyulu, R., Garai, N., Abhishek, Zhao, W. (2026). Improved grid-based semi-centennial reconstruction and diagnostic assessment of global water storage leveraging ensemble machine learning. *Journal of Geodesy*. https://doi.org/10.1007/s00190-026-02098-x
