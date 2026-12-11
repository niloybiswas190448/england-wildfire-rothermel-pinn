"""Shared event loader and spread physics for the PINN (m3) and the minimum-travel-time baseline (m4).

Units: x, y in km (British National Grid, origin at the domain centre); time t in hours since the event's first
VIIRS detection (UTC); rate of spread R in km/h; wind in m/s; fine dead fuel moisture m in % (dry mass).
"""
import os, glob, re
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, rasterio, xarray as xr
from pyproj import Transformer

ROOT = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SM = os.path.join(ROOT, "08_spread_model")
HOURLY = os.path.join(ROOT, "02_weather_climate/W1_ERA5_Land/hourly_event_windows")
FUEL_SCHEMES = {
    # development scheme (WorldCover 2021 + NFI + peat), used by the first batch
    "prelim": {"names": {0: "non-burnable", 1: "grass/herbaceous", 2: "heath/shrub/moss", 3: "bog on peat", 4: "broadleaf/mixed wood",
                         5: "conifer wood", 6: "cropland"},
               "fm": {1: "GR2", 2: "SH2", 3: "GS2", 4: "TL6", 5: "TL3", 6: "GR2"},
               "waf": {1: 0.4, 2: 0.4, 3: 0.4, 4: 0.15, 5: 0.15, 6: 0.4}},
    # final scheme: Living England Phase 4 habitats (p4_living_england.py)
    "le": {"names": {0: "non-burnable", 1: "semi-natural grassland", 2: "improved grassland", 3: "heather (dwarf shrub heath)",
                     4: "bog", 5: "bracken", 6: "fen/marsh/swamp", 7: "scrub", 8: "broadleaf/mixed wood", 9: "conifer wood",
                     10: "arable"},
           "fm": {1: "GR2", 2: "GR1", 3: "SH2", 4: "GS2", 5: "GR4", 6: "GR4", 7: "SH5", 8: "TL6", 9: "TL3", 10: "GR2"},
           "waf": {1: 0.4, 2: 0.4, 3: 0.4, 4: 0.4, 5: 0.4, 6: 0.4, 7: 0.4, 8: 0.15, 9: 0.15, 10: 0.4}},
}
# sensitivity S1 (one alternative Scott & Burgan mapping): heather SH2 -> SH5 (high-load shrub), semi-natural grass GR2 -> GR4
FUEL_SCHEMES["le_alt"] = {**FUEL_SCHEMES["le"], "fm": {**FUEL_SCHEMES["le"]["fm"], 1: "GR4", 3: "SH5"}}
SCHEME = os.environ.get("SPREAD_FUEL", "prelim")
CURING = os.environ.get("SPREAD_CURING", "schedule")   # schedule = month curing table (m4.LIVE_HERB); cured = S2, fully cured all year
FUEL_NAMES = FUEL_SCHEMES[SCHEME]["names"]
NFUEL = max(FUEL_NAMES) + 1
WIND = os.environ.get("SPREAD_WIND", "cfd")          # cfd = mass-consistent terrain wind (P5); uniform = ERA5 10 m wind as is (RQ2 ablation)
SUFFIX = ("" if SCHEME == "prelim" else f"_{SCHEME}") + ("" if WIND == "cfd" else f"_{WIND}wind") + ("" if CURING == "schedule" else f"_{CURING}")
RUN_DIR = os.path.join(SM, "pinn" + SUFFIX); os.makedirs(RUN_DIR, exist_ok=True)


def fuel_raster(eid):
    if SCHEME in ("le", "le_alt"):
        with rasterio.open(os.path.join(SM, "domains", f"event_{eid}_fuel_le.tif")) as s: return s.read(1).astype(np.int64)
    with rasterio.open(os.path.join(SM, "domains", f"event_{eid}.tif")) as s: return np.nan_to_num(s.read(8), nan=0).astype(np.int64)


def emc_simard(T_c, rh):
    """Equilibrium moisture content of fine dead fuel (%), Simard (1968), as used in the US NFDRS."""
    tf = T_c * 9 / 5 + 32
    return np.where(rh < 10, 0.03229 + 0.281073 * rh - 0.000578 * rh * tf,
           np.where(rh < 50, 2.22749 + 0.160107 * rh - 0.01478 * tf,
                    21.0606 + 0.005565 * rh ** 2 - 0.00035 * rh * tf - 0.483199 * rh))


def rh_from_dew(T_c, Td_c):
    a, b = 17.625, 243.04
    return np.clip(100 * np.exp(a * Td_c / (b + Td_c)) / np.exp(a * T_c / (b + T_c)), 1, 100)


def _netcdf_members(f):
    """The new CDS sometimes delivers a ZIP (data_0.nc instantaneous vars, data_1.nc accumulations) under a .nc name.
    Extract once into HOURLY/_unzipped/<name>/ and return the member paths; plain netCDF is returned as is."""
    import zipfile
    if not zipfile.is_zipfile(f): return [f]
    cache = os.path.join(HOURLY, "_unzipped", os.path.basename(f)[:-3]); os.makedirs(cache, exist_ok=True)
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            if n.endswith(".nc") and "/" not in n and ".." not in n and not os.path.exists(os.path.join(cache, n)):
                z.extract(n, cache)
    return sorted(os.path.join(cache, n) for n in os.listdir(cache) if n.endswith(".nc"))


class Event:
    def __init__(self, eid):
        ev = pd.read_csv(os.path.join(SM, "events/events_spread.csv"), parse_dates=["first_det_utc"])
        self.meta = ev[ev.event_id == eid].iloc[0]; self.eid = eid
        with rasterio.open(os.path.join(SM, "domains", f"event_{eid}.tif")) as s:
            st = s.read(); self.tr = s.transform; self.shape = s.shape
        with rasterio.open(os.path.join(SM, "wind", f"event_{eid}_wind_basis.tif")) as s:
            wb = s.read()
        self.x0, self.y1 = self.tr.c, self.tr.f
        ny, nx = self.shape
        self.cx, self.cy = self.x0 + nx * 15.0, self.y1 - ny * 15.0          # domain centre (m)
        self.hx, self.hy = nx * 0.015, ny * 0.015                            # half sizes (km)
        dem = st[0]
        gy, gx = np.gradient(np.where(np.isnan(dem), np.nanmean(dem), dem), 30.0)
        fuel = fuel_raster(eid)
        # raster layers on the 30 m grid, row 0 = north edge
        self.layers = {"dzdx": gx, "dzdy": -gy, "fuel": fuel,
                       "Se_u": wb[0], "Se_v": wb[1], "Sn_u": wb[3], "Sn_v": wb[4]}
        for k in ("Se_u", "Se_v", "Sn_u", "Sn_v"):
            self.layers[k] = np.nan_to_num(self.layers[k], nan=1.0 if k in ("Se_u", "Sn_v") else 0.0)
            if WIND == "uniform":                                   # identity basis: W = (u10, v10) everywhere
                self.layers[k] = np.full_like(self.layers[k], 1.0 if k in ("Se_u", "Sn_v") else 0.0)
        self.t0 = pd.Timestamp(self.meta.first_det_utc)
        self._detections(); self._perimeter(); self._forcing()

    # ---- coordinates
    def to_km(self, X, Y):
        return (np.asarray(X) - self.cx) / 1000.0, (np.asarray(Y) - self.cy) / 1000.0

    def grid_km(self):
        ny, nx = self.shape
        xs = (self.x0 + 15 + 30 * np.arange(nx) - self.cx) / 1000; ys = (self.y1 - 15 - 30 * np.arange(ny) - self.cy) / 1000
        return np.meshgrid(xs, ys)

    # ---- observations
    def _detections(self):
        d = pyogrio.read_dataframe(os.path.join(SM, "events/observations.gpkg"), layer="detections",
                                   where=f"event_id = {self.eid}", read_geometry=False)
        d = d.sort_values("t_h").reset_index(drop=True)
        d["xk"], d["yk"] = self.to_km(d.x, d.y)
        times = np.sort(d.t_h.unique())
        d["t_prev"] = d.t_h.map(lambda t: times[times < t].max() if (times < t).any() else -np.inf)
        # a detection is "new" if its centre is outside every footprint detected at an earlier overpass
        new = []
        for i, r in d.iterrows():
            e = d[d.t_h < r.t_h]
            inside = ((np.abs(e.xk - r.xk) <= e.scan / 2) & (np.abs(e.yk - r.yk) <= e.track / 2)).any()
            new.append(not inside)
        d["is_new"] = new
        self.det, self.overpass_times = d, times
        self.t_end = float(times.max()) + 12.0                               # fire considered out 12 h after last detection

    def _perimeter(self):
        try:
            p = pyogrio.read_dataframe(os.path.join(SM, "events/observations.gpkg"), layer="perimeters", where=f"event_id = {self.eid}")
        except Exception:
            p = None
        self.perimeter = p.geometry.iloc[0] if p is not None and len(p) else None

    # ---- hourly forcing at the domain centre (ERA5-Land): u10, v10 (m/s), fine fuel moisture (%)
    def _forcing(self):
        lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(self.cx, self.cy)
        t_lo = self.t0 - pd.Timedelta(hours=48); t_hi = self.t0 + pd.Timedelta(hours=self.t_end + 24)
        parts = []
        for f in glob.glob(os.path.join(HOURLY, "era5land_hourly_*_England.nc")):
            mt = re.match(r"era5land_hourly_(\d{4})(\d{2})_(\d{2})-(\d{2})_England\.nc$", os.path.basename(f))
            if mt:                                                   # window is in the name: skip files that cannot overlap
                y, mo, d0, d1 = map(int, mt.groups())
                if pd.Timestamp(y, mo, d1) + pd.Timedelta(days=1) < t_lo or pd.Timestamp(y, mo, d0) > t_hi: continue
            for g in _netcdf_members(f):
                try:
                    ds = xr.open_dataset(g, engine="netcdf4")
                except Exception as e:                       # e.g. a file still being downloaded: skip, do not crash
                    print(f"  skipping unreadable forcing file {os.path.basename(g)}: {type(e).__name__}", flush=True); continue
                with ds:
                    if "u10" not in ds: continue                 # the accumulated-variable member (tp) of a zipped delivery
                    tn = "valid_time" if "valid_time" in ds.coords else "time"
                    # nearest LAND cell: ERA5-Land is NaN over the sea, so a coastal fire must not take a sea cell
                    ia = np.where(np.abs(ds.latitude.values - lat) <= 0.3)[0]; io = np.where(np.abs(ds.longitude.values - lon) <= 0.3)[0]
                    sub = ds.isel(latitude=ia, longitude=io)
                    ok = sub.u10.isel({tn: 0}).notnull().values & sub.t2m.isel({tn: 0}).notnull().values
                    la, lo = np.meshgrid(sub.latitude.values, sub.longitude.values, indexing="ij")
                    dist = np.where(ok, np.hypot(la - lat, (lo - lon) * np.cos(np.radians(lat))) * 111.2, np.inf)
                    i, j = np.unravel_index(np.argmin(dist), dist.shape)
                    self.forcing_offset_km = float(dist[i, j])           # distance fire centre -> forcing cell (QC)
                    ds = sub.isel(latitude=i, longitude=j)
                    tt = pd.to_datetime(ds[tn].values)
                    if tt.max() < t_lo or tt.min() > t_hi: continue
                    parts.append(pd.DataFrame({"time": tt, "u10": ds.u10.values, "v10": ds.v10.values,
                                               "t2m": ds.t2m.values - 273.15, "d2m": ds.d2m.values - 273.15}))
        if not parts:
            raise FileNotFoundError(f"no ERA5-Land hourly file covers event {self.eid} ({t_lo} .. {t_hi})")
        h = pd.concat(parts).drop_duplicates("time").sort_values("time")
        h = h[(h.time >= t_lo) & (h.time <= t_hi)].dropna()
        h["rh"] = rh_from_dew(h.t2m.values, h.d2m.values)
        h["m"] = emc_simard(h.t2m.values, h.rh.values)
        h["t_h"] = (h.time - self.t0).dt.total_seconds() / 3600
        self.forcing = h.reset_index(drop=True)


# ---------------------------------------------------------------- shared evaluation (every model, every task)
def footprint_raster(ev, d):
    """Earliest detection time per 30 m cell from VIIRS scan x track footprints (inf where never detected)."""
    ny, nx = ev.shape; out = np.full((ny, nx), np.inf)
    for r in d.itertuples():
        X, Y = r.xk * 1000 + ev.cx, r.yk * 1000 + ev.cy
        i0, i1 = int((X - r.scan * 500 - ev.x0) // 30), int((X + r.scan * 500 - ev.x0) // 30)
        j0, j1 = int((ev.y1 - Y - r.track * 500) // 30), int((ev.y1 - Y + r.track * 500) // 30)
        sl = (slice(max(j0, 0), max(min(j1 + 1, ny), 0)), slice(max(i0, 0), max(min(i1 + 1, nx), 0)))
        out[sl] = np.minimum(out[sl], r.t_h)
    return out


def evaluate(ev, T, test, task):
    """T: predicted arrival time grid (h). test: held-out detections.
    burned_sorensen  mean over test overpass times t of Sorensen({T <= t}, {cells under any footprint detected by t})
                     penalises both over- and under-burning (the yardstick is coarse: 375 m footprints)
    hit_rate         share of test detections whose footprint has predicted arrival <= t_k
    early_rate       share of NEW test detections predicted to have arrived before the previous overpass (too early)
    false_alarm_ha   predicted burned area by the last test time that lies > 750 m from every detection footprint
    final_sorensen   vs EFFIS/EMS perimeter at t_end (a test only when the model never saw the perimeter)"""
    from scipy.ndimage import distance_transform_edt
    from shapely import contains_xy
    FP = footprint_raster(ev, ev.det)
    sor = []
    for t in np.sort(test.t_h.unique()):
        A, B = T <= t, FP <= t
        sor.append(2 * (A & B).sum() / max(A.sum() + B.sum(), 1))
    hit, early = [], []
    for r in test.itertuples():
        one = footprint_raster(ev, pd.DataFrame([r._asdict()])) < np.inf
        smin = T[one].min() if one.any() else np.inf
        hit.append(smin <= r.t_h)
        if r.is_new and np.isfinite(r.t_prev): early.append(smin <= r.t_prev)
    t_last = test.t_h.max() if len(test) else ev.t_end
    far = distance_transform_edt(~(FP < np.inf)) * 30 > 750
    GX, GY = ev.grid_km()
    fs = np.nan
    if ev.perimeter is not None:
        P = contains_xy(ev.perimeter, GX * 1000 + ev.cx, GY * 1000 + ev.cy); Bm = T <= ev.t_end
        fs = 2 * (P & Bm).sum() / max(P.sum() + Bm.sum(), 1)
    return {"task": task, "fuel_scheme": SCHEME, "wind": WIND, "curing": CURING, "n_test_det": len(test), "n_test_overpasses": int(test.t_h.nunique()),
            "burned_sorensen": float(np.mean(sor)) if sor else np.nan, "hit_rate": float(np.mean(hit)) if hit else np.nan,
            "early_rate": float(np.mean(early)) if early else np.nan, "false_alarm_ha": float(((T <= t_last) & far).sum() * 0.09),
            "final_sorensen": float(fs), "burned_area_end_ha": float((T <= ev.t_end).sum() * 0.09)}


def split(ev, task, tc=24.0, horizon=48.0):
    """recon: hold out every 4th overpass after the first. forecast: train t <= tc, test tc < t <= tc + horizon."""
    d = ev.det
    if task == "recon":
        test_t = ev.overpass_times[1:][3::4]
        return d[~d.t_h.isin(test_t)], d[d.t_h.isin(test_t)]
    return d[d.t_h <= tc], d[(d.t_h > tc) & (d.t_h <= tc + horizon)]
