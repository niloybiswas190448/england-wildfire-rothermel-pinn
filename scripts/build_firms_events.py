"""Build a unified UK active-fire table (FIRMS, 2000-11 .. 2026-11) and a VIIRS-based fire EVENT inventory.
Sources: country annual standard files (MODIS C6.1 2000-2025, VIIRS S-NPP 2012-2025, NOAA-20 2018-2025) +
the user's FIRMS archive/NRT downloads (S-NPP to 2026-11, NOAA-21 2023-03..2026-11, MODIS to 2026-10).
Filters: type 0 (presumed vegetation) or NRT (type unknown); VIIRS confidence n/h; MODIS confidence >= 30; on UK land (+500 m).
Persistent static sources removed: 375 m cells detected on >= 8 distinct days spanning >= 3 years.
Events: VIIRS detections linked if <= 1.5 km apart and <= 2 days apart (connected components)."""
import os, glob, zipfile, numpy as np, pandas as pd, geopandas as gpd, pyogrio
from scipy.spatial import cKDTree
R = r"D:\UCL_PHD\UK_Wildfire_Database"; D3 = os.path.join(R, "01_fire_labels", "D3_FIRMS_active_fire")
U = r"<RAW_DOWNLOADS>"
cols = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "instrument", "confidence", "frp", "daynight", "type", "scan", "track"]
parts = []
for f in glob.glob(os.path.join(D3, "country_annual", "*", "*.csv")):
    d = pd.read_csv(f, dtype={"acq_time": str, "confidence": str}); d["source"] = "country_SP_" + os.path.basename(f).split("_")[0]
    parts.append(d[[c for c in cols if c in d.columns] + ["source"]])
for z in ["DL_FIRE_M-C61_839310.zip", "DL_FIRE_SV-C2_839313.zip", "DL_FIRE_J2V-C2_839312.zip"]:
    zf = zipfile.ZipFile(os.path.join(U, z))
    for n in [n for n in zf.namelist() if n.endswith(".shp")]:
        d = pyogrio.read_dataframe(f"/vsizip/{U}/{z}/{n}", read_geometry=False); d.columns = [c.lower() for c in d.columns]
        d["acq_date"] = pd.to_datetime(d["acq_date"]).dt.strftime("%Y-%m-%d"); d["acq_time"] = d["acq_time"].astype(str).str.zfill(4)
        d["confidence"] = d["confidence"].astype(str); d["source"] = "user_" + n.replace(".shp", "")
        parts.append(d[[c for c in cols if c in d.columns] + ["source"]])
a = pd.concat(parts, ignore_index=True)
a["instrument"] = a["instrument"].astype(str).replace({"SNPP": "VIIRS"})
a["satellite"] = a["satellite"].astype(str).replace({"SNPP": "N", "N": "N", "1": "N20", "N20": "N20", "N21": "N21", "Terra": "Terra", "Aqua": "Aqua", "T": "Terra", "A": "Aqua"})
a.loc[a.source.str.contains("J2V"), "satellite"] = "N21"
a.loc[a.source.str.contains("jpss1"), "satellite"] = "N20"
a["lat5"], a["lon5"] = a.latitude.round(4), a.longitude.round(4)
a = a.sort_values("source").drop_duplicates(["lat5", "lon5", "acq_date", "acq_time", "satellite"]).drop(columns=["lat5", "lon5"])
a["date"] = pd.to_datetime(a.acq_date)
print("all detections after dedupe:", len(a), a.groupby("instrument").size().to_dict(), flush=True)
g = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.longitude, a.latitude), crs=4326).to_crs(27700)
uk = gpd.read_file(os.path.join(R, "00_boundaries", "Countries_December_2024_Boundaries_UK_BGC.gpkg"))[["CTRY24NM", "geometry"]]
ukb = uk.copy(); ukb["geometry"] = uk.buffer(500)
g = gpd.sjoin(g, ukb, how="inner", predicate="within").drop(columns="index_right")
g = g[~g.index.duplicated()]
print("on UK land (+500 m):", len(g), flush=True)
g["type"] = pd.to_numeric(g["type"], errors="coerce")
vi = g.instrument.eq("VIIRS")
conf_ok = np.where(vi, g.confidence.str.lower().str[0].isin(["n", "h"]), pd.to_numeric(g.confidence, errors="coerce") >= 30)
g = g[(g["type"].isna() | g["type"].eq(0)) & conf_ok].copy()
# persistent static sources (375 m cells)
g["cell"] = (g.geometry.x // 375).astype(int).astype(str) + "_" + (g.geometry.y // 375).astype(int).astype(str)
cs = g.groupby("cell").agg(ndays=("acq_date", "nunique"), y0=("date", "min"), y1=("date", "max"))
static = cs[(cs.ndays >= 8) & ((cs.y1 - cs.y0).dt.days >= 730)].index
g["static_flag"] = g.cell.isin(static)
print("vegetation-type, confident:", len(g), "| flagged persistent-static:", int(g.static_flag.sum()), flush=True)
g.drop(columns=["cell"]).to_file(os.path.join(D3, "firms_UK_unified_2000_2026_filtered.gpkg"), driver="GPKG")
# ---- VIIRS events
v = g[vi.reindex(g.index).fillna(False) & ~g.static_flag].copy().reset_index(drop=True)
t = (v.date - pd.Timestamp("2012-01-01")).dt.days.values.astype(float)
X = np.c_[v.geometry.x.values, v.geometry.y.values, t * (1500.0 / 2.0)]   # 2 days == 1.5 km
pairs = cKDTree(X).query_pairs(r=1500.0 * np.sqrt(2), output_type="ndarray")
dx = np.hypot(X[pairs[:, 0], 0] - X[pairs[:, 1], 0], X[pairs[:, 0], 1] - X[pairs[:, 1], 1]); dt = np.abs(t[pairs[:, 0]] - t[pairs[:, 1]])
pairs = pairs[(dx <= 1500) & (dt <= 2)]
parent = np.arange(len(v))
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i, j in pairs:
    ri, rj = find(i), find(j)
    if ri != rj: parent[ri] = rj
v["event_id"] = [find(i) for i in range(len(v))]
ev = v.groupby("event_id").agg(start=("date", "min"), end=("date", "max"), n_det=("frp", "size"), n_days=("acq_date", "nunique"),
        frp_sum=("frp", "sum"), frp_max=("frp", "max"), country=("CTRY24NM", lambda s: s.mode().iloc[0]),
        n_overpass=("acq_time", lambda s: s.nunique()))
hull = v.dissolve("event_id").geometry.convex_hull.buffer(187.5)
ev = gpd.GeoDataFrame(ev, geometry=hull.reindex(ev.index), crs=27700)
ev["duration_days"] = (ev.end - ev.start).dt.days + 1
ev["hull_area_ha"] = ev.area / 1e4
ev["year"] = ev.start.dt.year; ev["month"] = ev.start.dt.month
# match EFFIS perimeters (overlap + dates within 7 days)
ef = gpd.read_file(os.path.join(R, "01_fire_labels", "D1_EFFIS_burnt_areas", "effis_burnt_areas_UK_EPSG27700.gpkg"))[["id", "FIREDATE", "area_ha_bng", "geometry"]]
ef["FIREDATE"] = pd.to_datetime(ef.FIREDATE, errors="coerce")
j = gpd.sjoin(ev.reset_index(), ef, predicate="intersects", how="left")
j = j[(j.FIREDATE.isna()) | ((j.FIREDATE - j.start).dt.days.abs() <= 7)]
m = j.dropna(subset=["id"]).groupby("event_id").agg(effis_ids=("id", lambda s: ",".join(map(str, s.astype(int)))), effis_area_ha=("area_ha_bng", "sum"))
ev = ev.join(m)
ev.reset_index().to_file(os.path.join(D3, "viirs_fire_events_UK_2012_2026.gpkg"), driver="GPKG")
v.to_file(os.path.join(D3, "viirs_detections_with_event_id_UK.gpkg"), driver="GPKG")
# ---- feasibility summary
print("\nVIIRS events:", len(ev))
s = pd.DataFrame({k: [int((ev.n_days >= k).sum())] for k in [1, 2, 3, 4, 5, 7]}, index=["events with >= k detection days"]); print(s.to_string())
print("\n>=3 detection days by year x country:")
print(ev[ev.n_days >= 3].pivot_table(index="year", columns="country", values="n_det", aggfunc="size", fill_value=0).to_string())
print("\nEvents matched to an EFFIS perimeter:", int(ev.effis_ids.notna().sum()), "| of those with >=3 days:", int((ev.effis_ids.notna() & (ev.n_days >= 3)).sum()))
print("\nTop 25 events by detections:")
print(ev.sort_values("n_det", ascending=False)[["start", "end", "country", "n_det", "n_days", "n_overpass", "frp_max", "hull_area_ha", "effis_area_ha"]].head(25).round(0).to_string())
print("\nMonth distribution of events with >=2 days:", ev[ev.n_days >= 2].month.value_counts().sort_index().to_dict())
