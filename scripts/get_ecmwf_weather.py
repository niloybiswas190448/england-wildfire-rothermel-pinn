r"""ECMWF data stores (ONE free ECMWF account; the same personal access token works on CDS, EWDS and ADS).

 W2  CEMS fire danger indices from ERA5 (EWDS, cems-fire-historical-v1): FWI, FFMC, DMC, DC, ISI, BUI, on the
     interpolated 0.25 deg grid (the original reduced-Gaussian grid is offered in GRIB only, not NetCDF).
     One request per year (consolidated). For the latest year, the consolidated months are fetched, then the
     intermediate (provisional) months, both checked against the dataset's published constraints first.
 W1  ERA5-Land, England window, 0.1 deg. One HOURLY request per month (reanalysis-era5-land), reduced locally to daily
     fire-weather statistics (Tmax/Tmin/Tmean, 12 UTC T/RH/wind, RH min, VPD max, wind max, soil moisture, skin T max);
     the hourly file is then deleted. Precipitation is not taken here (HadUK-Grid 1 km rain is used instead).
 W1h ERA5-Land hourly for fire-event windows (wind shifts), kept hourly.
 D9  CAMS GFAS (ADS): DEFERRED. The ADS form has no area option, so each monthly request is a global 0.1 deg file
     (several GB) to keep England only. GFAS country totals are already in D2; FIRMS gives FRP at finer resolution.

ECMWF usage policy (announcement 22 Oct 2026): submit requests one at a time and only valid requests; accounts that
send repeated invalid requests are disabled. This script therefore validates each request against the dataset's
public constraints before sending, runs strictly sequentially, and STOPS at the first error (no blind retries).

SET-UP (once): register at https://www.ecmwf.int, accept each dataset licence, then put the token alone in
%USERPROFILE%\.ecmwf_token (or set ECMWF_TOKEN).
Usage: python get_ecmwf_weather.py test                      (two tiny requests, written to a temp folder, then deleted)
       python get_ecmwf_weather.py fwi 2001 2026
       python get_ecmwf_weather.py era5land_daily 2001 2026
       python get_ecmwf_weather.py all                       (fwi 2001-2026, then era5land_daily 2001-2026)
       python get_ecmwf_weather.py era5land_hourly 2025-06-20 2025-07-10   (event window)"""
import os, sys, datetime, calendar, zipfile, tempfile, shutil, json, urllib.request
import numpy as np, xarray as xr, cdsapi
sys.path.insert(0, os.path.dirname(__file__)); from dl import _log
R = r"D:\UCL_PHD\UK_Wildfire_Database\02_weather_climate"
AREA = [56.0, -6.6, 49.8, 2.0]   # N, W, S, E  - England study area (England + 5 km buffer, rounded out); UK was [61.0, -8.8, 49.8, 2.0]
BASE = {"cds": "https://cds.climate.copernicus.eu", "ewds": "https://ewds.climate.copernicus.eu", "ads": "https://ads.atmosphere.copernicus.eu"}
FWI_VARS = ["fire_weather_index", "fine_fuel_moisture_code", "duff_moisture_code", "drought_code",
            "initial_fire_spread_index", "build_up_index"]
E5L_VARS = ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
            "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "skin_temperature"]
TODAY = datetime.date.today()

def tok():
    t = os.environ.get("ECMWF_TOKEN"); p = os.path.join(os.path.expanduser("~"), ".ecmwf_token")
    if not t and os.path.exists(p): t = open(p).read().strip()
    if not t: sys.exit("No ECMWF token: set ECMWF_TOKEN or create %USERPROFILE%/.ecmwf_token")
    return t
def client(store): return cdsapi.Client(url=BASE[store] + "/api", key=tok(), quiet=True)
def now(): return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
def log(did, req, dst, note=""): _log([now(), did, str(req)[:300], dst, os.path.getsize(dst), "", "OK", note])

STORE_OF = {"cems-fire-historical-v1": "ewds", "reanalysis-era5-land": "cds", "cams-global-fire-emissions-gfas": "ads"}
def check(dataset, req):
    """Pre-flight check against the dataset's published constraints. Single-valued keys must all sit in one rule;
    every value of each multi-valued key must then be allowed by at least one of those rules. Keys the constraints do
    not mention (area, download_format) are not checked here."""
    rules = constraints(STORE_OF[dataset], dataset)
    keys = set(k for r in rules for k in r)
    as_list = {k: (v if isinstance(v, list) else [v]) for k, v in req.items() if k in keys}
    single = {k: v[0] for k, v in as_list.items() if len(v) == 1}
    ok = [r for r in rules if all(v in r.get(k, [v]) for k, v in single.items())]
    if not ok: return f"no published rule allows {single}"
    for k, vals in as_list.items():
        bad = [v for v in vals if not any(v in r.get(k, [v]) for r in ok)]
        if bad: return f"{k} values not allowed with {single}: {bad[:5]}"
    return None

def retrieve(c, did, dataset, req, dst):
    """One request; on any error log FAILED and stop the whole run (ECMWF disables accounts that resubmit bad requests)."""
    why = check(dataset, req)
    if why:
        _log([now(), did, str(req)[:300], dst, 0, "", "FAILED", f"pre-flight check, not sent: {why}"[:250]])
        sys.exit(f"NOT SENT (pre-flight check failed) {dataset}: {why}")
    try:
        c.retrieve(dataset, req, dst)
    except Exception as e:
        _log([now(), did, str(req)[:300], dst, 0, "", "FAILED", f"{type(e).__name__}: {str(e)[:250]}"])
        if os.path.exists(dst): os.remove(dst)
        sys.exit(f"STOPPED at {dataset} {dst}: {type(e).__name__}: {e}")

_CONS = {}
def constraints(store, dataset):
    if dataset not in _CONS:
        with urllib.request.urlopen(f"{BASE[store]}/api/catalogue/v1/collections/{dataset}/constraints.json", timeout=60) as r:
            _CONS[dataset] = json.load(r)
    return _CONS[dataset]
def covered(store, dataset, fixed, month, days):
    """True if every (month, day) is allowed by some constraint rule that also allows all `fixed` values."""
    rules = [r for r in constraints(store, dataset)
             if all(all(v in r.get(k, [v]) for v in (vals if isinstance(vals, list) else [vals])) for k, vals in fixed.items())
             and month in r.get("month", [month])]
    return all(any(d in r.get("day", [d]) for r in rules) for d in days)
def days_of(y, m): return [f"{d:02d}" for d in range(1, calendar.monthrange(y, m)[1] + 1)]

# ---------------------------------------------------------------- W2 fire danger indices
def fwi(y0, y1):
    c = client("ewds"); ds_id = "cems-fire-historical-v1"
    out = os.path.join(R, "W2_CEMS_fire_danger"); os.makedirs(out, exist_ok=True)
    for y in range(y0, y1 + 1):
        for dtype, tag in (("consolidated_dataset", ""), ("intermediate_dataset", "_intermediate")):
            dst = os.path.join(out, f"cems_fire_historical_v1_ERA5_{y}{tag}_England.nc")
            if os.path.exists(dst): continue
            fixed = {"dataset_type": dtype, "product_type": "reanalysis", "year": str(y), "variable": FWI_VARS,
                     "grid": "0.25/0.25", "data_format": "netcdf", "system_version": "4_1"}
            full = [f"{m:02d}" for m in range(1, 13) if covered("ewds", ds_id, fixed, f"{m:02d}", days_of(y, m))]
            if dtype == "consolidated_dataset":
                if not full: continue
                months, reqs = full, [(full, None)]
            else:
                cons = os.path.join(out, f"cems_fire_historical_v1_ERA5_{y}_England.nc")
                if not os.path.exists(cons): continue            # need the consolidated file first to know where it ends
                with xr.open_dataset(cons) as cd:
                    tk = "valid_time" if "valid_time" in cd.dims else "time"
                    have = set(cd.indexes[tk].month)
                full = [m for m in full if int(m) not in have]
                nxt = [f"{m:02d}" for m in range(1, 13) if m not in have and f"{m:02d}" not in full and int(full[-1] if full else 0) < m]
                partial = None
                if nxt:   # first month after the full ones: keep only the days the dataset already has
                    dd = [d for d in days_of(y, int(nxt[0])) if covered("ewds", ds_id, fixed, nxt[0], [d])]
                    if dd: partial = (nxt[0], dd)
                reqs = ([(full, None)] if full else []) + ([([partial[0]], partial[1])] if partial else [])
                if not reqs: continue
                months = full + ([partial[0]] if partial else [])
            parts = []
            for i, (ms, dd) in enumerate(reqs):
                req = {"product_type": "reanalysis", "variable": FWI_VARS, "dataset_type": dtype, "system_version": ["4_1"],
                       "year": [str(y)], "month": ms, "day": dd or [f"{d:02d}" for d in range(1, 32)],
                       "grid": "0.25/0.25", "data_format": "netcdf", "area": AREA}
                part = dst if len(reqs) == 1 else dst.replace(".nc", f".part{i}.nc")
                retrieve(c, "W2", ds_id, req, part); parts.append(part); print("OK", part, flush=True)
            if len(parts) > 1:
                m = xr.concat([xr.open_dataset(p).load() for p in parts], dim=[k for k in ("valid_time", "time") if k in xr.open_dataset(parts[0]).dims][0])
                m.to_netcdf(dst); [os.remove(p) for p in parts]
            log("W2", f"{ds_id} {dtype} {y} months {months}", dst, f"{dtype}; England window {AREA}")

# ---------------------------------------------------------------- W1 ERA5-Land hourly -> daily fire-weather stats
def _open_any(path):
    if zipfile.is_zipfile(path):
        d = tempfile.mkdtemp(dir=os.path.dirname(path)); zipfile.ZipFile(path).extractall(d)
        ds = xr.merge([xr.open_dataset(os.path.join(d, f)).load() for f in os.listdir(d) if f.endswith(".nc")], compat="override")
        shutil.rmtree(d); return ds
    return xr.open_dataset(path).load()

def reduce_daily(h):
    t = "valid_time" if "valid_time" in h.dims else "time"
    h = h.drop_vars([v for v in ("expver", "number") if v in h.coords or v in h.data_vars], errors="ignore")
    T = h["t2m"] - 273.15; Td = h["d2m"] - 273.15
    es = 6.112 * np.exp(17.62 * T / (243.12 + T)); ea = 6.112 * np.exp(17.62 * Td / (243.12 + Td))
    rh = (100 * ea / es).clip(0, 100); vpd = (es - ea).clip(min=0) / 10; ws = np.hypot(h["u10"], h["v10"])
    noon = h[t].dt.hour == 12
    g = lambda x: x.resample({t: "1D"})
    out = xr.Dataset({
        "t2m_max": g(T).max(), "t2m_min": g(T).min(), "t2m_mean": g(T).mean(), "t2m_12utc": g(T.where(noon)).max(),
        "d2m_mean": g(Td).mean(), "d2m_min": g(Td).min(),
        "rh_min": g(rh).min(), "rh_mean": g(rh).mean(), "rh_12utc": g(rh.where(noon)).max(),
        "vpd_max": g(vpd).max(), "ws_mean": g(ws).mean(), "ws_max": g(ws).max(), "ws_12utc": g(ws.where(noon)).max(),
        "u10_mean": g(h["u10"]).mean(), "v10_mean": g(h["v10"]).mean(),
        "swvl1_mean": g(h["swvl1"]).mean(), "swvl2_mean": g(h["swvl2"]).mean(), "skt_max": g(h["skt"] - 273.15).max()})
    units = {"t2m": "degC", "d2m": "degC", "rh": "%", "vpd": "kPa", "ws": "m s-1", "u10": "m s-1", "v10": "m s-1", "swvl": "m3 m-3", "skt": "degC"}
    for v in out.data_vars: out[v].attrs["units"] = next(u for k, u in units.items() if v.startswith(k))
    out = out.rename({t: "time"}).astype("float32")
    out.attrs.update(source="ERA5-Land hourly (reanalysis-era5-land), Copernicus Climate Change Service; daily statistics over UTC days",
                     note="RH/VPD from Magnus (Alduchov & Eskridge 1996) on hourly t2m/d2m; *_12utc = value at 12:00 UTC")
    return out

def era5land_daily(y0, y1):
    c = client("cds"); ds_id = "reanalysis-era5-land"
    out = os.path.join(R, "W1_ERA5_Land", "daily_from_hourly"); os.makedirs(out, exist_ok=True)
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            if datetime.date(y, m, calendar.monthrange(y, m)[1]) > TODAY - datetime.timedelta(days=6): break   # ERA5-Land ~5-day latency
            dst = os.path.join(out, f"era5land_daily_{y}{m:02d}_England.nc")
            if os.path.exists(dst): continue
            req = {"variable": E5L_VARS, "year": str(y), "month": f"{m:02d}", "day": days_of(y, m),
                   "time": [f"{hh:02d}:00" for hh in range(24)], "data_format": "netcdf", "download_format": "unarchived", "area": AREA}
            tmp = dst + ".hourly.tmp"
            retrieve(c, "W1", ds_id, req, tmp)
            d = reduce_daily(_open_any(tmp))
            if d.sizes["time"] != calendar.monthrange(y, m)[1]: sys.exit(f"STOPPED: {dst} has {d.sizes['time']} days")
            d.to_netcdf(dst + ".tmp", encoding={v: {"zlib": True, "complevel": 4} for v in d.data_vars}); os.replace(dst + ".tmp", dst)
            os.remove(tmp); log("W1", req, dst, "hourly reduced to daily fire-weather stats; hourly deleted"); print("OK", dst, flush=True)

def era5land_hourly(d0, d1):
    c = client("cds"); out = os.path.join(R, "W1_ERA5_Land", "hourly_event_windows"); os.makedirs(out, exist_ok=True)
    a, b = datetime.date.fromisoformat(d0), datetime.date.fromisoformat(d1)
    days = [a + datetime.timedelta(i) for i in range((b - a).days + 1)]
    for ym in sorted({(d.year, d.month) for d in days}):
        dd = [f"{d.day:02d}" for d in days if (d.year, d.month) == ym]
        dst = os.path.join(out, f"era5land_hourly_{ym[0]}{ym[1]:02d}_{dd[0]}-{dd[-1]}_England.nc")
        if os.path.exists(dst): continue
        req = {"variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "2m_dewpoint_temperature",
                            "volumetric_soil_water_layer_1", "total_precipitation"],
               "year": str(ym[0]), "month": f"{ym[1]:02d}", "day": dd, "time": [f"{h:02d}:00" for h in range(24)],
               "data_format": "netcdf", "download_format": "unarchived", "area": AREA}
        retrieve(c, "W1h", "reanalysis-era5-land", req, dst); log("W1h", req, dst); print("OK", dst, flush=True)

# ---------------------------------------------------------------- test
def test():
    tmpd = tempfile.mkdtemp(prefix="ecmwf_test_")
    try:
        f = os.path.join(tmpd, "fwi.nc")
        fixed = {"dataset_type": "consolidated_dataset", "product_type": "reanalysis", "year": "2025", "variable": FWI_VARS[:1], "grid": "0.25/0.25", "data_format": "netcdf"}
        assert covered("ewds", "cems-fire-historical-v1", fixed, "07", ["01", "02"]), "constraint check failed for FWI test"
        retrieve(client("ewds"), "TEST", "cems-fire-historical-v1",
                 {"product_type": "reanalysis", "variable": ["fire_weather_index"], "dataset_type": "consolidated_dataset",
                  "system_version": ["4_1"], "year": ["2025"], "month": ["07"], "day": ["01", "02"], "grid": "0.25/0.25",
                  "data_format": "netcdf", "area": AREA}, f)
        d = xr.open_dataset(f); print("FWI test OK:", dict(d.sizes), list(d.data_vars), "FWI range", float(d[list(d.data_vars)[0]].min()), float(d[list(d.data_vars)[0]].max())); d.close()
        g = os.path.join(tmpd, "e5l.nc")
        retrieve(client("cds"), "TEST", "reanalysis-era5-land",
                 {"variable": ["2m_temperature", "2m_dewpoint_temperature"], "year": "2025", "month": "07", "day": ["01"],
                  "time": ["11:00", "12:00"], "data_format": "netcdf", "download_format": "unarchived", "area": AREA}, g)
        h = _open_any(g); print("ERA5-Land test OK:", dict(h.sizes), list(h.data_vars), "t2m C range", float(h.t2m.min()) - 273.15, float(h.t2m.max()) - 273.15)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

if __name__ == "__main__":
    w = sys.argv[1]
    if w == "test": test()
    elif w == "fwi": fwi(int(sys.argv[2]), int(sys.argv[3]))
    elif w == "era5land_daily": era5land_daily(int(sys.argv[2]), int(sys.argv[3]))
    elif w == "era5land_hourly": era5land_hourly(sys.argv[2], sys.argv[3])
    elif w == "all": fwi(2001, TODAY.year); era5land_daily(2001, TODAY.year); print("ALL DONE", flush=True)
    elif w == "gfas": sys.exit("D9 GFAS is deferred: the ADS form has no area option (global 0.1 deg files of several GB per month). See docstring.")
    else: sys.exit(__doc__)
