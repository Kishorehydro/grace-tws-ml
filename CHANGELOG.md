# Changelog

Changes that affect results or how the code is run. Dates are commit dates.

## 2026-12-04
- Added two baselines with no learned parameters: climatology (training-period seasonal cycle per cell) and one-month persistence. Every learned model beats climatology (basin NSE 0.61–0.72 against 0.45). Persistence (0.70) is reported as a reference only, because it needs last month's GRACE value and cannot fill gaps or reconstruct pre-2002 months.
- Added `environment.yml` (Python 3.11, the CI version) and `scripts/reproduce.py`, which downloads the data and regenerates every result in one command.
- Reran the comparison over 10 seeds; the existing model results reproduced exactly.

## 2026-12-04 (earlier)
- Repeated the model comparison over 10 random seeds (`scripts/run_seeds.py`). The Transformer has the best mean basin NSE (0.72 ± 0.04) and ranks first on 7 of 10 seeds. The single-run scores reported earlier (LSTM 0.71, Transformer 0.74) were favourable seeds.
- Seeded training for reproducibility, unit tests and GitHub Actions CI.

## 2026-12-03
- Added a model card (`docs/model_card.md`): data, evaluation split, intended use and limits.

## 2026-11-30
- Added citation metadata (`CITATION.cff`).

## 2026-11-29
- First release: ridge, random forest, LSTM and Transformer comparison for the Godavari basin, with a 1948–2024 ensemble reconstruction.
