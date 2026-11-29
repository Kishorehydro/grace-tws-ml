"""Load GRACE, GLDAS and ERA5 grids and align them on a common monthly 0.5-degree grid."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

GRACE_FILE = "GRACE/JPL/GRCTellus.JPL.200204_202501.GLO.RL06.3M.MSCNv04CRI_Godavari.nc"
GLDAS_FILE = "GLDAS/GLDAS_NOAH_1948_2024_JPLgrid_Godavari.nc"
ERA5_FILE = "Precipitation/ERA5/ERA5_Total_Monthly_Precipitation_mm_Godavari.nc"

GLDAS_VARS = [
    "Soil_Moisture", "SWE_inst", "Rainf_f_tavg", "Evap_tavg",
    "Tair_f_inst", "Qs_acc", "Qsb_acc", "Qair_f_inst",
]


def _to_month(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(times.to_period("M").to_timestamp())


def _decode(ds: xr.Dataset, name: str, units: str) -> xr.Dataset:
    raw = ds[name].values
    origin, unit = units.split(" since ")
    ts = pd.Timestamp(unit.replace("T00:00:00+00:00", ""))
    delta = pd.to_timedelta(raw, unit={"days": "D", "seconds": "s"}[origin])
    return ds.assign_coords({name: _to_month(ts + delta)}).rename({name: "time"})


def load_grace(root: Path) -> xr.DataArray:
    """JPL mascon TWSA (cm), one value per calendar month (duplicates averaged)."""
    ds = xr.open_dataset(root / GRACE_FILE, decode_times=False)
    ds = _decode(ds, "time", ds["time"].attrs["units"])
    da = ds["lwe_thickness"].groupby("time").mean()
    return da.rename("twsa").astype("float32")


def load_gldas(root: Path) -> xr.Dataset:
    ds = xr.open_dataset(root / GLDAS_FILE, decode_times=False)
    ds = _decode(ds, "time", ds["time"].attrs["units"])
    return ds[GLDAS_VARS].astype("float32")


def load_era5(root: Path, like: xr.DataArray) -> xr.DataArray:
    """ERA5 monthly precipitation (mm), averaged onto the 0.5-degree GRACE grid."""
    ds = xr.open_dataset(root / ERA5_FILE, decode_times=False)
    ds = _decode(ds, "valid_time", ds["valid_time"].attrs["units"])
    pr = ds["tp_monthly_total"].sortby("lat")
    pr = pr.interp(lat=like.lat, lon=like.lon, method="linear")
    return pr.groupby("time").mean().rename("era5_precip").astype("float32")


def build_dataset(root: str | Path) -> xr.Dataset:
    """Merge all inputs on the GLDAS time axis (1948 onward). GRACE is NaN outside its record."""
    root = Path(root)
    grace = load_grace(root)
    gldas = load_gldas(root)
    era5 = load_era5(root, grace)
    ds = xr.merge([gldas, era5], join="inner")
    ds["twsa"] = grace.reindex(time=ds.time)
    mask = np.isfinite(grace).any("time") & np.isfinite(gldas["Soil_Moisture"]).all("time")
    ds["mask"] = mask
    return ds
