"""Download the Godavari input grids (GRACE JPL mascon, GLDAS Noah, ERA5) used in the experiment.

The files are the basin subsets distributed with the TWS100 application.
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/Kishorehydro/TWS100/main/"
FILES = [
    "GRACE/JPL/GRCTellus.JPL.200204_202501.GLO.RL06.3M.MSCNv04CRI_Godavari.nc",
    "GLDAS/GLDAS_NOAH_1948_2024_JPLgrid_Godavari.nc",
    "Precipitation/ERA5/ERA5_Total_Monthly_Precipitation_mm_Godavari.nc",
]

def download(root: Path) -> None:
    for f in FILES:
        dest = Path(root) / f
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", f)
        urllib.request.urlretrieve(BASE + f, dest)


if __name__ == "__main__":
    download(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
