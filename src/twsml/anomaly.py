"""Basin averages, seasonal anomalies and trends for gridded monthly TWSA.

These are the standard steps before any analysis of GRACE storage: area-weighted
basin means, a regular monthly calendar on which missing months are NaN,
removal of the mean seasonal cycle, and linear trends in cm per year that
refuse to fit when too few months are available.
"""
import numpy as np
import xarray as xr

DAYS_PER_YEAR = 365.25


def basin_mean(da: xr.DataArray, lat: str = "lat", lon: str = "lon") -> xr.DataArray:
    """Mean over a regular lat/lon grid, weighted by cos(latitude) for cell area.

    NaN cells (outside the basin mask) are skipped and their weight is dropped.
    """
    weights = np.cos(np.deg2rad(da[lat]))
    return da.weighted(weights).mean(dim=(lat, lon))


def to_monthly(da: xr.DataArray) -> xr.DataArray:
    """Put a series on a regular month-start calendar; missing months become NaN.

    GRACE dates sit mid-month and skip months (including the 2017-18 GRACE to
    GRACE-FO gap). Resampling makes the gaps explicit.
    """
    return da.resample(time="MS").mean()


def climatology(da: xr.DataArray, base_period: slice | None = None) -> xr.DataArray:
    """Mean value for each calendar month, optionally over a base period only."""
    ref = da.sel(time=base_period) if base_period is not None else da
    return ref.groupby("time.month").mean("time")


def deseasonalize(da: xr.DataArray, base_period: slice | None = None) -> xr.DataArray:
    """Subtract the monthly climatology, leaving interannual anomalies."""
    clim = climatology(da, base_period)
    return (da.groupby("time.month") - clim).drop_vars("month")


def linear_trend(da: xr.DataArray, min_months: int = 24) -> xr.DataArray:
    """Least-squares trend along time, in units per year (cm/yr for TWSA).

    Works on a single series or on a grid (one trend per cell). Cells with
    fewer than `min_months` valid months get NaN instead of an unstable fit.
    """
    t = (da["time"] - da["time"][0]) / np.timedelta64(1, "D") / DAYS_PER_YEAR
    valid = da.notnull()
    n = valid.sum("time")
    t_v = t.where(valid)
    t_mean = t_v.sum("time") / n
    y_mean = da.sum("time", skipna=True) / n
    cov = ((t_v - t_mean) * (da - y_mean)).sum("time", skipna=True)
    var = ((t_v - t_mean) ** 2).sum("time", skipna=True)
    slope = cov / var
    return slope.where(n >= min_months).rename("trend")
