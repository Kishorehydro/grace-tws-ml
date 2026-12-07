# -*- coding: utf-8 -*-
"""
00_check_inputs.py  --  run this FIRST. Checks every input path used by the
R2 scripts, opens each netCDF file (metadata only, fast) and checks the
variable names, grid and time span the scripts expect. Nothing is written
except Second_review_analysis\\00_input_check.txt.

Run it from the R2_codes folder in Spyder (Run file, F5). Do not run
r2_common.py or r2_style.py on their own: they are imported by the other
scripts and do nothing by themselves.
"""
import os
import sys
import importlib
import xarray as xr
import r2_common as C

lines, problems = [], []


def out(s=""):
    print(s); lines.append(s)


def check_nc(label, path, need_vars=(), need_3d=False, used_by=""):
    if not os.path.exists(path):
        out(f"  [MISSING] {label}: {path}   (used by {used_by})"); problems.append(label); return
    raw_time = False
    try:
        ds = C.standardize(xr.open_dataset(path))
    except Exception:             # WaterGAP: 'years since' (yearly) or a 360_day calendar (monthly)
        try:
            ds = xr.open_dataset(path, decode_times=False); raw_time = True
        except Exception as e:
            out(f"  [ERROR]   {label}: cannot open ({e})"); problems.append(label); return
    except Exception as e:
        out(f"  [ERROR]   {label}: cannot open ({e})"); problems.append(label); return
    info = f"vars={list(ds.data_vars)[:6]}"
    if raw_time and "time" in ds.coords:
        info += f", time '{ds.time.attrs.get('units', '')}' {float(ds.time[0]):g}..{float(ds.time[-1]):g} ({ds.sizes['time']}; read by 06 without date decoding)"
    elif "time" in ds.coords:
        info += f", time {str(ds.time.values[0])[:7]}..{str(ds.time.values[-1])[:7]} ({ds.sizes['time']})"
    if "lat" in ds.coords:
        info += f", grid {ds.sizes['lat']}x{ds.sizes['lon']}"
    miss = [v for v in need_vars if v not in ds.data_vars]
    if need_3d:
        try:
            C.detect_3d_var(ds)
        except ValueError:
            miss.append("(no time x lat x lon variable)")
    if miss:
        out(f"  [VARS?]   {label}: missing {miss}; {info}"); problems.append(label)
    else:
        out(f"  [OK]      {label}: {info}")
    ds.close()


def check_file(label, path, used_by=""):
    if path and os.path.exists(path):
        out(f"  [OK]      {label}: {path}")
    else:
        out(f"  [MISSING] {label}: {path}   (used by {used_by})"); problems.append(label)


out(f"Python {sys.version.split()[0]}")
out("\nPackages")
for m in ("numpy", "scipy", "pandas", "xarray", "netCDF4", "matplotlib", "cartopy", "geopandas", "shapely",
          "pyproj", "rasterio", "openpyxl", "tqdm"):
    try:
        mod = importlib.import_module(m)
        out(f"  [OK]      {m} {getattr(mod, '__version__', '')}")
    except ImportError:
        out(f"  [MISSING] {m}  ->  conda install -c conda-forge {m}"); problems.append(m)

out("\nGRACE TWSA (02)")
for s, p in C.GRACE_FILES.items():
    check_nc(f"GRACE {s}", p, need_3d=True, used_by="02")
out("\nGLDAS (02, 03)")
for m, p in C.GLDAS_FILES.items():
    check_nc(f"GLDAS {m}", p, need_vars=tuple(C.GLDAS_VARS[m].values()), used_by="02, 03")
out("\nR1 GWSA with runoff (02b, 03 comparison only)")
for s, p in C.OLD_GWSA_FILES.items():
    check_nc(f"R1 GWSA {s}", p, need_vars=("GWSA",), used_by="02b, 03")
out("\nPrecipitation (03, 08)")
for k, p in C.PRECIP_FILES.items():
    check_nc(f"P {k}", p, need_3d=True, used_by="03, 08")
out("\nMasks and boundaries (01, all maps)")
check_nc("GIC mask", C.GIC_MASK_FILE, used_by="01")
check_file("Land shapefile", C.LAND_SHP, used_by="01, all maps")
if C.OUT_ROOT.endswith("_noPF"):
    out("  [not needed] Permafrost PERPROB: this is the no-permafrost run (01_mask_no_permafrost.py)")
else:
    check_file("Permafrost PERPROB (Obu et al. 2019)", C.PERMAFROST_TIF, used_by="01")
out("\nPopulation (04, 05)")
check_file("Population", C.POP_FILE, used_by="04, 05")
out("\nWaterGAP 2.2e net abstraction (06)")
for v in ("anag", "ptotwwgw", "pirrwwgw", "pmanwwgw"):
    check_nc(f"WaterGAP {v} ({C.WATERGAP_FREQ[v]})", C.watergap_file(v), need_vars=(v,), used_by="06")
check_file("WaterGAP continental area", C.WATERGAP_CONTAREA_FILE, used_by="06")
out("\nIn-situ validation (07)")
try:
    src = open(os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "07_insitu_validation.py"), encoding="utf-8").read()
    for name in ("INSITU_FILE", "INDIA_SHP", "USA_SHP"):
        line = next(l for l in src.splitlines() if l.startswith(name + " ="))
        path = line.split("=", 1)[1].split("#")[0].strip().lstrip("r").strip("\"'")
        if name == "INSITU_FILE":
            check_file(name, path, used_by="07")
        else:   # optional: 07 falls back to Natural Earth outlines when missing
            out(f"  [{'OK' if os.path.exists(path) else 'optional, not found - Natural Earth used'}] {name}: {path}")
except Exception as e:
    out(f"  could not read 07 paths: {e}")

out("\nOutput folder")
os.makedirs(C.OUT_ROOT, exist_ok=True)
out(f"  [OK]      {C.OUT_ROOT}")

out("\n" + ("All inputs found." if not problems else f"{len(problems)} problem(s): {', '.join(problems)}"))
with open(os.path.join(C.OUT_ROOT, "00_input_check.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
