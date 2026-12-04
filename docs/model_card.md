# Model card: Godavari TWSA reconstruction

A short summary of what the models in this repository do, how they were tested, and where they should not be trusted. Numbers come from `results/test_metrics.csv` and `results/splits.json`.

## Task

Predict the monthly terrestrial water storage anomaly (TWSA, cm) in each 0.5° grid cell of the Godavari basin (106 cells) from land-surface and climate drivers, then use the trained models to reconstruct storage for 1948–2024.

## Models

| Model | Input | Notes |
|---|---|---|
| Ridge regression | 9 drivers at lags 0, 1, 2, 3, 6 and 12 months, plus month sin/cos | Baseline |
| Random forest | Same lagged table | |
| LSTM | 12-month window of drivers | 2 layers, 64 units |
| Transformer encoder | 12-month window of drivers | 2 layers, 4 heads, d_model 64 |
| Ensemble | Mean of RF, LSTM and Transformer | Used for the 1948–2024 reconstruction |

## Data

- **Target:** JPL RL06.3 mascons (GRACE and GRACE-FO), 2002-04 to 2025-01.
- **Drivers:** GLDAS Noah soil moisture, SWE, rainfall, evaporation, air temperature, humidity, surface and subsurface runoff; ERA5 monthly precipitation averaged to 0.5°.
- **Scaling:** each feature is standardised with training-period statistics only.

## Evaluation

Split by time, with no shuffling:

| Split | Period | Months with GRACE data |
|---|---|---|
| Train | 2002-04 to 2014-12 | 139 |
| Validation (early stopping) | 2015 to 2016 | 17 |
| Test | 2017 to 2024 | 82 |

Test-period results, mean over 10 random seeds:

| Model | Basin NSE, mean ± sd (range) | Basin RMSE (cm) | Basin r | Median cell NSE | Cells with NSE > 0.5 | Seeds ranked first |
|---|---|---|---|---|---|---|
| Climatology (baseline) | 0.45 | 11.9 | 0.89 | 0.53 | 51% | 0 |
| Ridge (baseline) | 0.68 ± 0.00 | 9.1 | 0.94 | 0.56 | 52% | 2 |
| Random forest | 0.61 ± 0.00 | 10.0 | 0.93 | 0.51 | 51% | 0 |
| LSTM | 0.66 ± 0.02 (0.61–0.69) | 9.3 | 0.95 | 0.56 | 55% | 1 |
| Transformer | **0.72 ± 0.04** (0.66–0.77) | **8.5** | **0.96** | **0.61** | 59% | **7** |
| Ensemble | 0.67 ± 0.02 (0.65–0.69) | 9.2 | 0.95 | 0.58 | 55% | 0 |
| *Persistence (reference)* | *0.70* | *8.7* | *0.85* | *0.62* | *100%* | – |

Persistence uses last month's GRACE value. It cannot fill gaps or reconstruct pre-2002 months, so it is a yardstick for how much the month-to-month memory of storage explains, not a competing method.

The test period is mostly GRACE-FO, so it also checks whether models trained on GRACE transfer across the 2017–2018 mission gap.

## Intended use

- Basin-scale and cell-scale monthly TWSA where natural climate variability dominates storage change.
- Filling the GRACE/GRACE-FO gap and single missing months inside 2002–2024.
- A teaching and benchmarking example for sequence models on gridded hydrological data.

## Not suitable for

- **Groundwater depletion trends.** No input represents pumping or reservoir operation, so abstraction-driven trends cannot be reproduced. Skill is lowest in the western and central basin; abstraction is one untested explanation.
- **Pre-2002 values as ground truth.** The 1948–2001 reconstruction has no GRACE data to check against. Compare it with independent reconstructions and well records before use.
- **Other basins without retraining.** All models are trained on this basin only.

## Known limitations

- One basin and about 13 years of training data. Across 10 seeds the Transformer's basin NSE ranges from 0.66 to 0.77, and the LSTM does not beat ridge regression on average.
- All models underestimate the larger seasonal amplitudes after 2019. This lowers NSE more than r.
- The ensemble is a plain mean; no weighting or uncertainty estimate is provided.
