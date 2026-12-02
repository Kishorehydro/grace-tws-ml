import numpy as np
import pandas as pd
import pytest
import xarray as xr

from twsml.anomaly import basin_mean, deseasonalize, linear_trend, to_monthly

TIME = pd.date_range("2003-01-01", "2012-12-01", freq="MS")


def _series(trend_cm_per_yr=1.5, amp=10.0):
    years = np.asarray((TIME - TIME[0]).days) / 365.25
    season = amp * np.sin(2 * np.pi * (np.asarray(TIME.month) - 1) / 12)
    return xr.DataArray(trend_cm_per_yr * years + season, coords={"time": TIME}, dims="time")


def test_trend_recovers_known_slope():
    assert float(linear_trend(_series(1.5, amp=0.0))) == pytest.approx(1.5, rel=1e-6)


def test_trend_survives_gaps():
    da = _series(-2.0, amp=0.0)
    da[60:71] = np.nan  # an 11-month gap, like 2017-18
    assert float(linear_trend(da)) == pytest.approx(-2.0, rel=1e-6)


def test_trend_needs_enough_months():
    da = _series()
    da[20:] = np.nan
    assert np.isnan(float(linear_trend(da, min_months=24)))


def test_trend_per_cell():
    lat = [17.25, 17.75]
    grid = xr.concat([_series(1.0, 0.0), _series(-3.0, 0.0)], dim="lat").assign_coords(lat=lat)
    out = linear_trend(grid)
    assert out.sel(lat=17.25) == pytest.approx(1.0, rel=1e-6)
    assert out.sel(lat=17.75) == pytest.approx(-3.0, rel=1e-6)


def test_deseasonalize_removes_cycle():
    anom = deseasonalize(_series(trend_cm_per_yr=0.0, amp=10.0))
    assert float(abs(anom).max()) == pytest.approx(0.0, abs=1e-9)


def test_to_monthly_exposes_missing_months():
    mid = pd.to_datetime(["2016-01-16", "2016-02-15", "2016-05-16"])
    da = xr.DataArray([1.0, 2.0, 3.0], coords={"time": mid}, dims="time")
    m = to_monthly(da)
    assert m.sizes["time"] == 5
    assert int(m.isnull().sum()) == 2


def test_basin_mean_weights_by_latitude():
    da = xr.DataArray(
        [[0.0], [1.0]], coords={"lat": [0.0, 60.0], "lon": [80.0]}, dims=("lat", "lon")
    )
    # cos(0) = 1, cos(60) = 0.5  ->  (0*1 + 1*0.5) / 1.5
    assert float(basin_mean(da)) == pytest.approx(1 / 3)


def test_basin_mean_skips_cells_outside_mask():
    da = xr.DataArray(
        [[2.0, np.nan], [2.0, 2.0]], coords={"lat": [17.0, 18.0], "lon": [77.0, 78.0]},
        dims=("lat", "lon"),
    )
    assert float(basin_mean(da)) == pytest.approx(2.0)
