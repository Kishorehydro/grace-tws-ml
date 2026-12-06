# Data dictionary

Inputs used by `src/twsml/data.py`, as loaded by `scripts/download_data.py`. All grids are monthly and on the 0.5° JPL mascon grid (11 × 19 cells, 106 inside the basin).

## Target

| Variable | Source | Units | Period | Notes |
|---|---|---|---|---|
| `lwe_thickness` → `twsa` | JPL RL06.3 mascons (GRACE, GRACE-FO) | cm (equivalent water height) | 2002-04 to 2025-01 | Anomaly relative to the JPL baseline. Months with two solutions are averaged. Missing months, including the 2017-07 to 2018-05 mission gap, stay NaN. |

## Drivers

The GLDAS file has no unit attributes. The units below are the standard GLDAS Noah units, and the 5th–95th percentile ranges over the basin agree with them. Every driver is standardised with training-period statistics before modelling, so the units do not affect the models.

| Variable | Meaning | Units | 5th–95th percentile in basin |
|---|---|---|---|
| `Soil_Moisture` | Total column soil moisture | kg m⁻² (= mm) | 384 to 814 |
| `SWE_inst` | Snow water equivalent | kg m⁻² | 0 everywhere |
| `Rainf_f_tavg` | Rainfall rate | kg m⁻² s⁻¹ | 0 to 1.3 × 10⁻⁴ |
| `Evap_tavg` | Evapotranspiration | kg m⁻² s⁻¹ | 3.0 × 10⁻⁶ to 4.5 × 10⁻⁵ |
| `Tair_f_inst` | Near-surface air temperature | K | 293 to 307 |
| `Qs_acc` | Surface runoff | kg m⁻² per 3 h | 0 to 0.18 |
| `Qsb_acc` | Subsurface (baseflow) runoff | kg m⁻² per 3 h | 0.001 to 0.54 |
| `Qair_f_inst` | Specific humidity | kg kg⁻¹ | 0.005 to 0.021 |
| `tp_monthly_total` → `era5_precip` | ERA5 total monthly precipitation, interpolated from 0.25° to 0.5° | mm per month | 0 to 400 |

GLDAS covers 1948-01 to 2024-12 (924 months) and ERA5 covers 1940-01 to 2025-05. The model inputs keep only the months both cover.

## Notes for users

- **Snow is always zero in the Godavari basin.** `SWE_inst` carries no information here and could be dropped. It is kept so that the same code runs in basins with snow.
- **Seasonal encoding:** two more features, sin and cos of the calendar month, are added in `features.py`.
- **Basin mask:** a cell is used when GRACE has at least one value and GLDAS soil moisture is complete for every month.
