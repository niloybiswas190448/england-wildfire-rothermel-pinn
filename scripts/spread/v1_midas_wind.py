"""V1 (RQ2 verification): terrain-resolved (mass-consistent) wind vs uniform ERA5-Land wind, both against MIDAS hourly
station wind, during the fire-weather windows of the training period (2012-2024; the 2025-26 hold-out windows are not used).

Why station-centred domains: only 11 station/fire pairs lie inside the fire domains, too few to test RQ2. The same solver
(p5_cfd_wind.solve, unchanged) is therefore run on a 6.4 km domain centred on every MIDAS station. Two unit solves per
station give the linear response S_east, S_north at the anemometer (10 m AGL), so for any hour
    U_cfd = ue * S_east + vn * S_north      (ue, vn = ERA5-Land u10, v10 at the station's nearest land cell)
    U_era = (ue, vn)                        (the uniform-wind ablation of the spread model)
Roughness: one open-terrain value z0 = 0.03 m for the whole domain (WMO anemometer siting is open terrain; this isolates
the terrain effect and avoids a land-cover dependency). Unit of analysis for inference = station (paired over stations).

Usage:  python v1_midas_wind.py basis     -> 08_spread_model/results/wind_verification/station_basis.csv (+ speedup_fields.npz)
        python v1_midas_wind.py pairs     -> .../hourly_pairs.parquet
"""
import os, re, sys, glob, time
import numpy as np, pandas as pd, rasterio, xarray as xr
from rasterio.warp import reproject, Resampling
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(__file__))
import p5_cfd_wind as p5
from spread_common import HOURLY, _netcdf_members

ROOT = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MID = os.path.join(ROOT, r"02_weather_climate\W4_MIDAS_Open\hourly_weather")
OUT = os.path.join(ROOT, r"08_spread_model\results\wind_verification"); os.makedirs(OUT, exist_ok=True)
DEMT = glob.glob(os.path.join(ROOT, r"04_terrain\T5_Copernicus_DEM_GLO30\tiles\*.tif"))
HALF, N30 = 3195.0, 213                      # 213 x 30 m = 71 x 90 m columns; the station is the centre column (35, 35)
KN = 0.514444
TO_BNG = Transformer.from_crs(4326, 27700, always_xy=True)


def stations():
    rows = []
    for f in glob.glob(os.path.join(MID, "*_capability.csv")):
        meta = {}
        for line in open(f, encoding="utf-8", errors="ignore"):
            p = line.strip().split(",")
            if p[0] in ("location", "height", "src_id", "observation_station"): meta[p[0]] = p[2:]
            if p[0] == "data": break
        if "location" not in meta: continue
        lat, lon = float(meta["location"][0]), float(meta["location"][1]); x, y = TO_BNG.transform(lon, lat)
        rows.append({"src_id": int(meta["src_id"][0]), "name": meta.get("observation_station", [""])[0], "lat": lat, "lon": lon, "x": x, "y": y,
                     "height_m": float(meta["height"][0]) if "height" in meta else np.nan, "file": f.replace("_capability.csv", ".parquet")})
    return pd.DataFrame(rows).drop_duplicates("src_id")


def tile_bounds(p):
    m = re.search(r"_([NS])(\d+)_00_([EW])(\d+)_00_DEM", os.path.basename(p))
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1); lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lon, lat


TB = {p: tile_bounds(p) for p in DEMT}


def active(S, min_h=500):
    """Stations with >= min_h hourly wind reports in 2012-2024 (many MIDAS stations closed earlier). Cached."""
    p = os.path.join(OUT, "station_activity.csv")
    if not os.path.exists(p):
        n = []
        for s in S.itertuples():
            d = pd.read_parquet(s.file, columns=["ob_time", "wind_speed", "wind_speed_unit_id"])
            t = pd.to_datetime(d.ob_time)
            n.append(int(((t.dt.year >= 2012) & (t.dt.year <= 2024) & d.wind_speed.notna() & (d.wind_speed_unit_id == 4)).sum()))
        pd.DataFrame({"src_id": S.src_id, "n_wind_2012_2024": n}).to_csv(p, index=False)
    A = pd.read_csv(p)
    return S[S.src_id.isin(A.src_id[A.n_wind_2012_2024 >= min_h])].reset_index(drop=True)


def dem_domain(x, y):
    x0, y1 = x - HALF, y + HALF; tr = rasterio.Affine(30, 0, x0, 0, -30, y1)
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform([x0, x0 + 2 * HALF, x0, x0 + 2 * HALF], [y1, y1, y1 - 2 * HALF, y1 - 2 * HALF])
    dem = np.full((N30, N30), np.nan, np.float32)
    for p, (tlon, tlat) in TB.items():
        if max(lon) < tlon or min(lon) > tlon + 1 or max(lat) < tlat or min(lat) > tlat + 1: continue
        d = np.full((N30, N30), np.nan, np.float32)
        with rasterio.open(p) as s:
            reproject(rasterio.band(s, 1), d, dst_transform=tr, dst_crs="EPSG:27700", dst_nodata=np.nan, resampling=Resampling.bilinear, src_nodata=s.nodata)
        dem = np.where(np.isnan(dem), d, dem)
    return dem


def basis():
    S = active(stations()); out = os.path.join(OUT, "station_basis.csv")
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["src_id"])
    fields = dict(np.load(os.path.join(OUT, "speedup_fields.npz"))) if os.path.exists(os.path.join(OUT, "speedup_fields.npz")) else {}
    rows = done.to_dict("records")
    for k, s in enumerate(S.itertuples()):
        if s.src_id in set(done.src_id): continue
        t = time.time(); dem = dem_domain(s.x, s.y)
        if np.isnan(dem).mean() > 0.3: print(s.src_id, "skip: DEM missing (sea or outside tiles)", flush=True); continue
        dem = np.where(np.isnan(dem), np.nanmin(dem), dem)                  # sea cells inside the domain -> lowest land level
        zs, z0, dz, zf = p5.column_grid(dem, np.ones_like(dem))             # fuel class 1 -> z0 = 0.03 m everywhere
        r = {"src_id": s.src_id}
        for d in ("east", "north"):
            U, fluid, zc, res, divmax = p5.solve(zs, z0, dz, zf, d)
            u, v, w = p5.agl_slice(dict(zip("xyz", U)), fluid, zc, zs)
            r[f"S{d[0]}_u"], r[f"S{d[0]}_v"] = float(u[35, 35]), float(v[35, 35]); r[f"divmax_{d}"] = divmax
            if d == "east": fields[str(s.src_id)] = np.hypot(u, v).astype(np.float16)
        jj, ii = np.indices(dem.shape); rr = np.hypot((ii - 106) * 30, (jj - 106) * 30)
        r.update(elev_m=float(dem[106, 106]), relief_m=float(np.percentile(dem, 95) - np.percentile(dem, 5)),
                 tpi_2km_m=float(dem[106, 106] - dem[rr <= 2000].mean()), seconds=round(time.time() - t, 1))
        rows.append(r); print(k, s.src_id, s.name, {a: round(b, 2) for a, b in r.items() if isinstance(b, float)}, flush=True)
        if len(rows) % 20 == 0:
            pd.DataFrame(rows).to_csv(out, index=False); np.savez_compressed(os.path.join(OUT, "speedup_fields.npz"), **fields)
    pd.DataFrame(rows).merge(S, on="src_id").to_csv(out, index=False); np.savez_compressed(os.path.join(OUT, "speedup_fields.npz"), **fields)
    print("basis done", len(rows), flush=True)


def pairs():
    B = pd.read_csv(os.path.join(OUT, "station_basis.csv"))
    files = []
    for f in sorted(glob.glob(os.path.join(HOURLY, "era5land_hourly_*_England.nc"))):
        y = int(re.match(r"era5land_hourly_(\d{4})", os.path.basename(f)).group(1))
        if y <= 2024: files.append(f)                                       # hold-out windows (2025-26) are never used
    era, grids = [], {}
    for f in files:
        for g in _netcdf_members(f):
            with xr.open_dataset(g, engine="netcdf4") as ds:
                if "u10" not in ds: continue
                tn = "valid_time" if "valid_time" in ds.coords else "time"
                key = (ds.latitude.size, ds.longitude.size, round(float(ds.latitude[0]), 3), round(float(ds.longitude[0]), 3))
                if key not in grids:                                        # nearest LAND cell per station, once per distinct grid
                    ok = ds.u10.isel({tn: 0}).notnull().values
                    la, lo = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
                    idx = []
                    for s in B.itertuples():
                        dist = np.where(ok, np.hypot(la - s.lat, (lo - s.lon) * np.cos(np.radians(s.lat))) * 111.2, np.inf)
                        idx.append(np.unravel_index(np.argmin(dist), dist.shape) + (float(dist.min()),))
                    grids[key] = idx
                    B["era_offset_km"] = [i[2] for i in idx]
                idx = grids[key]
                ii = np.array([i[0] for i in idx]); jj = np.array([i[1] for i in idx])
                u = ds.u10.values[:, ii, jj]; v = ds.v10.values[:, ii, jj]; tt = pd.to_datetime(ds[tn].values)
                era.append(pd.DataFrame({"time": np.repeat(tt, len(B)), "src_id": np.tile(B.src_id.values, len(tt)),
                                         "ue": u.ravel(), "vn": v.ravel()}))
    E = pd.concat(era).dropna().drop_duplicates(["time", "src_id"]); hours = pd.DatetimeIndex(E.time.unique())
    obs = []
    for s in B.itertuples():
        d = pd.read_parquet(s.file, columns=["ob_time", "wind_direction", "wind_speed", "wind_speed_unit_id"])
        d["time"] = pd.to_datetime(d.ob_time); d = d[d.time.isin(hours) & d.wind_speed.notna()].drop_duplicates("time", keep="last")
        d = d[d.wind_speed_unit_id == 4]
        obs.append(pd.DataFrame({"time": d.time, "src_id": s.src_id, "obs_ws": d.wind_speed * KN, "obs_dir": d.wind_direction}))
    O = pd.concat(obs)
    P = O.merge(E, on=["time", "src_id"]).merge(B[["src_id", "Se_u", "Se_v", "Sn_u", "Sn_v"]], on="src_id")
    P["era_ws"] = np.hypot(P.ue, P.vn); P["cfd_u"] = P.ue * P.Se_u + P.vn * P.Sn_u; P["cfd_v"] = P.ue * P.Se_v + P.vn * P.Sn_v
    P["cfd_ws"] = np.hypot(P.cfd_u, P.cfd_v)
    P["era_dir"] = (np.degrees(np.arctan2(-P.ue, -P.vn)) % 360); P["cfd_dir"] = (np.degrees(np.arctan2(-P.cfd_u, -P.cfd_v)) % 360)
    P[["time", "src_id", "obs_ws", "obs_dir", "era_ws", "era_dir", "cfd_ws", "cfd_dir"]].to_parquet(os.path.join(OUT, "hourly_pairs.parquet"))
    B.to_csv(os.path.join(OUT, "station_basis.csv"), index=False)
    print("pairs", len(P), "stations", P.src_id.nunique(), "hours", P.time.nunique(), "windows", len(files), flush=True)


if __name__ == "__main__":
    {"basis": basis, "pairs": pairs}[sys.argv[1]]()
