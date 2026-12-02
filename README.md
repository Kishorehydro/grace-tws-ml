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

| Model | Basin NSE | Basin RMSE (cm) | Basin r | Median cell NSE | Cells with NSE > 0.5 |
|---|---|---|---|---|---|
| Ridge (baseline) | 0.68 | 9.1 | 0.94 | 0.56 | 52% |
| Random forest | 0.61 | 10.0 | 0.93 | 0.51 | 50% |
| LSTM | 0.71 | 8.6 | 0.96 | 0.60 | 60% |
| Transformer | **0.74** | **8.2** | **0.96** | **0.65** | 58% |
| Ensemble | 0.70 | 8.8 | 0.95 | 0.61 | 58% |

![Per-cell NSE on the test period](results/figures/nse_maps.png)

**What the numbers show**
- The sequence models beat the lagged-feature models. The Transformer scores best on basin-scale and median per-cell NSE.
- All models capture the timing of the monsoon cycle (r ≈ 0.95). They underestimate the larger seasonal amplitudes that GRACE-FO records after 2019, which lowers NSE more than r.
- Skill is lowest in a band across the western and central basin. One possible cause is groundwater abstraction, which none of the inputs represent. I have not tested this.

## Limitations

- **No human water use:** none of the inputs represent groundwater pumping or reservoir operation. Trends driven by abstraction cannot be reproduced.
- **Short record:** one basin and about 13 years of training data. The ranking of models can change with other random seeds. A multi-seed comparison is the next step.
- **Unverified pre-2002 output:** the reconstruction before 2002 has no GRACE data to check against. It should be compared with independent reconstructions (e.g. Humphrey & Gudmundsson 2019) and with groundwater wells.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py data
python scripts/run_experiment.py --data data --out results
```

Outputs:
- `results/test_metrics.csv`
- the two figures
- `results/twsa_reconstruction_godavari.nc`: the 1948–2024 ensemble reconstruction

## Tests

```bash
pip install numpy pandas xarray pytest
pytest -q
```

The tests check the evaluation metrics against hand-computed values, confirm that missing GRACE months are skipped rather than turning a score into NaN, and check that the sequence windows and lagged tables never use drivers from after the target month. GitHub Actions runs them on every push.

## Anomalies and trends

`twsml.anomaly` holds the steps used before any analysis of the GRACE record:

```python
from twsml.anomaly import basin_mean, to_monthly, deseasonalize, linear_trend

basin = to_monthly(basin_mean(tws))      # cos(lat)-weighted, gaps become NaN
anom = deseasonalize(basin)              # remove the mean seasonal cycle
trend = linear_trend(to_monthly(tws))    # cm/yr per grid cell, NaN if < 24 valid months
```

## Layout

```
src/twsml/data.py       load and align GRACE, GLDAS, ERA5 on a monthly 0.5° grid
src/twsml/features.py   per-cell lagged tables and 12-month sequence windows
src/twsml/models.py     LSTM and Transformer regressors, training loop with early stopping
src/twsml/metrics.py    NSE, RMSE, Pearson r, per-cell metrics
src/twsml/anomaly.py    area-weighted basin mean, monthly calendar, deseasonalised anomalies, trends (cm/yr)
scripts/run_experiment.py  end-to-end training, evaluation and figures
tests/                  unit tests for metrics and feature construction
```

## Related

- [TWS100](https://github.com/Kishorehydro/TWS100): a MATLAB GUI for century-scale TWS reconstruction, comparison and SHAP sensitivity analysis.

## Citation

If you use this code, please cite it with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button). The global ensemble reconstruction that motivated this work is described in:

Anjaneyulu, R., Garai, N., Abhishek, Zhao, W. (2026). Improved grid-based semi-centennial reconstruction and diagnostic assessment of global water storage leveraging ensemble machine learning. *Journal of Geodesy*. https://doi.org/10.1007/s00190-026-02098-x
