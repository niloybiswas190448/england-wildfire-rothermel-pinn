r"""W3 HadUK-Grid v1.3.2 (Met Office, CEDA; covers to Dec 2025) and W4 MIDAS Open hourly weather (CEDA).
REQUIRES a free CEDA account. Provide credentials ONE of these ways (never hard-code them in this file):
   set CEDA_TOKEN=<access token generated at https://services.ceda.ac.uk  (MyCEDA > access tokens)>
   or put the token alone in  %USERPROFILE%\.ceda_token
STUDY AREA = England (+5 km buffer). HadUK-Grid files are cropped on the fly to the England box (BNG x 75-665 km,
y 0-665 km) and re-encoded to int16 (scale 0.1, deflate); the raw UK file is deleted. Raw 1 km daily files are
~73 MB/month/variable; after crop + int16 expect roughly 6-8 MB. MIDAS: only stations inside the England study area. Output root can be moved to another
drive with   set WEATHER_BULK_ROOT=E:\some\folder
Usage:  python get_ceda_haduk_midas.py haduk_daily 2010 2025
        python get_ceda_haduk_midas.py haduk_monthly 2001 2025
        python get_ceda_haduk_midas.py midas 2010 2025"""
import os, sys, re, io, time, requests, numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, os.path.dirname(__file__)); from dl import _log
import datetime
REPO = r"D:\UCL_PHD\UK_Wildfire_Database\02_weather_climate"
ROOT = os.environ.get("WEATHER_BULK_ROOT", REPO)
BASE = "https://dap.ceda.ac.uk/badc/ukmo-hadobs/data/insitu/MOHC/HadOBS/HadUK-Grid/v1.3.2.ceda/1km/"
MIDAS = "https://dap.ceda.ac.uk/badc/ukmo-midas-open/data/uk-hourly-weather-obs/dataset-version-202607/"
def token():
    t = os.environ.get("CEDA_TOKEN")
    p = os.path.join(os.path.expanduser("~"), ".ceda_token")
    if not t and os.path.exists(p): t = open(p).read().strip()
    if not t: sys.exit("No CEDA token found: set CEDA_TOKEN or create %USERPROFILE%/.ceda_token (see docstring).")
    return t
S = requests.Session()
def get(url, auth=False, timeout=120, tries=6):
    """GET with retries: CEDA drops connections now and then; back off 30 s, 60 s, ... instead of aborting the run."""
    import time
    for k in range(tries):
        try:
            return S.get(url, headers={"Authorization": f"Bearer {TOK}"} if auth else None, timeout=timeout)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            if k == tries - 1: raise
            print(f"  retry {k + 1}/{tries - 1} after {type(e).__name__}", flush=True); time.sleep(30 * (k + 1))
def listing(url):
    return re.findall(r'href="([^"?/][^"]*)"', get(url, timeout=60).text)
def latest(url):
    return sorted(h for h in listing(url) if re.match(r"v\d{8}/", h))[-1]
def now(): return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
ENG_X, ENG_Y = (75000, 665000), (0, 665000)   # BNG metres; England study area bounds 77.7-660.6 km E, 0.4-662.5 km N

def get_file(url, dest):
    for a in range(6):
        try:
            with S.get(url, headers={"Authorization": f"Bearer {TOK}"}, stream=True, timeout=300) as r:
                if r.status_code in (401, 403) or "login" in r.url: sys.exit(f"CEDA refused the token (HTTP {r.status_code}).")
                r.raise_for_status()
                with open(dest + ".part", "wb") as f:
                    for c in r.iter_content(1 << 20): f.write(c)
            os.replace(dest + ".part", dest); return dest
        except SystemExit: raise
        except Exception as e:
            time.sleep(10 * (a + 1)); err = e
    _log([now(), "W3/W4", url, dest, 0, "", "FAILED", str(err)]); return None

def recompress(src, dst, var):
    ds = xr.open_dataset(src)
    ds = ds.sel(projection_x_coordinate=slice(*ENG_X), projection_y_coordinate=slice(*ENG_Y))  # England crop
    enc = {var: dict(dtype="int16", scale_factor=0.1, add_offset=0.0, _FillValue=-32768, zlib=True, complevel=5, shuffle=True,
                     chunksizes=(min(ds.sizes["time"], 31), min(ds.sizes["projection_y_coordinate"], 145), min(ds.sizes["projection_x_coordinate"], 90)))}
    for v in ds.data_vars:
        if v != var: enc[v] = dict(zlib=True, complevel=5)
    ds.load().to_netcdf(dst + ".part", encoding=enc); ds.close()
    os.replace(dst + ".part", dst)

def haduk(freq, y0, y1):
    vars_ = ["tasmax", "tasmin", "rainfall"] if freq == "day" else ["tasmax", "tasmin", "rainfall", "hurs", "sfcWind", "sun", "pv"]
    only = os.environ.get("HADUK_VARS")          # e.g. HADUK_VARS=tasmin : lets one process per variable run in parallel
    if only: vars_ = [v for v in vars_ if v in only.split(",")]
    for v in vars_:
        d = BASE + f"{v}/{freq}/"; ver = latest(d)
        files = [h for h in listing(d + ver) if h.endswith(".nc") and y0 <= int(re.search(r"_(\d{4})\d{2}", h).group(1)) <= y1]
        out = os.path.join(ROOT, "W3_HadUK_Grid", "1km", freq, v); os.makedirs(out, exist_ok=True)
        print(v, freq, ver, len(files), "files", flush=True)
        for fn in files:
            dst = os.path.join(out, fn.replace(".nc", "_England_int16.nc"))
            if os.path.exists(dst): continue
            raw = os.path.join(out, fn)
            if get_file(d + ver + fn, raw):
                rs = os.path.getsize(raw); recompress(raw, dst, v); os.remove(raw)
                _log([now(), "W3", d + ver + fn, dst, os.path.getsize(dst), "", "OK", f"cropped to England box + int16 from {rs} bytes ({ver})"])
                print("OK", fn, f"{rs/1e6:.0f}->{os.path.getsize(dst)/1e6:.0f} MB", flush=True)

def england_station_ids():
    """src_ids of MIDAS stations inside England + 5 km buffer, from the dataset's own station-metadata file."""
    import geopandas as gpd, shapely
    meta = [h for h in listing(MIDAS) if h.endswith("station-metadata.csv")]
    if not meta:
        print("WARNING: no station-metadata.csv found; downloading all UK stations", flush=True); return None
    txt = S.get(MIDAS + meta[0], headers={"Authorization": f"Bearer {TOK}"}, timeout=120).text
    i = txt.find("\ndata\n"); df = pd.read_csv(io.StringIO(txt[i + 6:]), low_memory=False)
    df = df[df.iloc[:, 0] != "end data"]
    poly = gpd.read_file(os.path.join(os.path.dirname(REPO), "00_boundaries", "england_study_area_5km_buffer_wgs84.gpkg")).geometry.iloc[0]
    df.columns = [c.strip().lower() for c in df.columns]
    lat = next((c for c in df.columns if "lat" in c), None); lon = next((c for c in df.columns if "lon" in c), None)
    sid = next((c for c in df.columns if c in ("src_id", "station_id", "id")), None)
    if not (lat and lon and sid):
        print("WARNING: station-metadata columns not recognised", df.columns.tolist(), "- downloading all UK stations", flush=True); return None
    inside = shapely.contains_xy(poly, pd.to_numeric(df[lon], errors="coerce"), pd.to_numeric(df[lat], errors="coerce"))
    ids = set(pd.to_numeric(df.loc[inside, sid], errors="coerce").dropna().astype(int)); print(len(ids), "of", len(df), "MIDAS stations in England study area", flush=True)
    return ids

def midas(y0, y1):
    keep = ["ob_time", "src_id", "wind_direction", "wind_speed", "wind_speed_unit_id", "max_gust_speed", "air_temperature",
            "dewpoint", "wetb_temp", "rltv_hum", "msl_pressure", "visibility", "cld_ttl_amt_id", "prcp_amt", "prcp_dur"]
    out = os.path.join(ROOT, "W4_MIDAS_Open", "hourly_weather"); os.makedirs(out, exist_ok=True)
    eng = england_station_ids()
    for county in [h for h in listing(MIDAS) if h.endswith("/") and not h.startswith(".")]:
        for st in [h for h in listing(MIDAS + county) if re.match(r"\d+_", h)]:
            dst = os.path.join(out, f"{county.strip('/')}__{st.strip('/')}.parquet")
            if os.path.exists(dst): continue
            if eng is not None and int(st.split("_")[0]) not in eng: continue   # outside England study area
            base = MIDAS + county + st
            cap = [h for h in listing(base) if h.endswith("capability.csv")]
            qc = base + "qc-version-1/"
            try: yrs = [h for h in listing(qc) if h.endswith(".csv") and y0 <= int(h[-8:-4]) <= y1]
            except Exception: continue
            if not yrs: continue
            frames = []
            for fn in yrs:
                r = get(qc + fn, auth=True, timeout=300)
                if r.status_code != 200: continue
                txt = r.text; i = txt.find("\ndata\n")
                df = pd.read_csv(io.StringIO(txt[i + 6:]), low_memory=False)
                df = df[df.iloc[:, 0] != "end data"]
                frames.append(df[[c for c in keep if c in df.columns]])
            if cap:
                c = get(base + cap[0], auth=True, timeout=120)
                open(dst.replace(".parquet", "_capability.csv"), "wb").write(c.content)
            if frames:
                pd.concat(frames).to_parquet(dst, index=False)
                _log([now(), "W4", base, dst, os.path.getsize(dst), "", "OK", f"{len(yrs)} yearly files {y0}-{y1}"])
                print("OK", county, st, len(yrs), "years", flush=True)

if __name__ == "__main__":
    TOK = token()
    what, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if what == "haduk_daily": haduk("day", y0, y1)
    elif what == "haduk_monthly": haduk("mon", y0, y1)
    elif what == "midas": midas(y0, y1)
