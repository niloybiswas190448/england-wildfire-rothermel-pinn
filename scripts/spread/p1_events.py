"""P1 + P2 (MANUSCRIPT_PLAN section 5): select spread events and build their observation sets.

Inputs  01_fire_labels/D3_FIRMS_active_fire/england_events_ge2days.csv  (event table, already regime-tagged)
        01_fire_labels/D3_FIRMS_active_fire/viirs_detections_with_event_id_UK.gpkg
        01_fire_labels/D1_EFFIS_burnt_areas/effis_burnt_areas_UK_EPSG27700.gpkg
        01_fire_labels/D7_CEMS_rapid_mapping/EMSR*/...DEL_PRODUCT*.zip
Outputs 08_spread_model/events/events_spread.csv   one row per event: tier, regime, hold-out flag, domain bounds
        08_spread_model/events/observations.gpkg    layer detections: VIIRS points + footprint polygons, t_h since first detection
                                                    layer perimeters: best final perimeter per event (EMS > EFFIS)
Tiers: A >= 4 overpasses & >= 15 detections; B >= 3 & >= 10; A+ >= 10 & >= 50 (A+ is a subset of A, A of B).
Hold-out: events starting 2025-01-01 or later (frozen test set; never used before the model is frozen).
"""
import os, re, glob, zipfile
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
from shapely.geometry import box
from shapely.ops import unary_union

R = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FL = os.path.join(R, "01_fire_labels")
OUT = os.path.join(R, "08_spread_model", "events"); os.makedirs(OUT, exist_ok=True)
GRID, BUF = 30.0, 2000.0

ev = pd.read_csv(os.path.join(FL, r"D3_FIRMS_active_fire\england_events_ge2days.csv"))
managed = ev.likely_managed_burn.astype(str).str.lower().eq("true")
ev = ev[~managed & (ev.n_overpass >= 3) & (ev.n_det >= 10)].copy()
ev["tier"] = np.where((ev.n_overpass >= 10) & (ev.n_det >= 50), "A+", np.where((ev.n_overpass >= 4) & (ev.n_det >= 15), "A", "B"))
ev["holdout"] = pd.to_datetime(ev.start) >= "2025-01-01"
ev["zone"] = np.where(ev.regime.str.startswith("upland"), "upland", "lowland")

# detections -> BNG points with UTC time and an axis-aligned scan x track footprint
ids = ",".join(str(i) for i in ev.event_id)
det = pyogrio.read_dataframe(os.path.join(FL, r"D3_FIRMS_active_fire\viirs_detections_with_event_id_UK.gpkg"), where=f"event_id IN ({ids})")
det = det.to_crs(27700)
det["time_utc"] = pd.to_datetime(det.acq_date.astype(str)) + pd.to_timedelta(det.acq_time.astype(int) // 100, "h") + pd.to_timedelta(det.acq_time.astype(int) % 100, "min")
det["t_h"] = (det.time_utc - det.groupby("event_id").time_utc.transform("min")).dt.total_seconds() / 3600
det["overpass"] = det.groupby("event_id").time_utc.rank(method="dense").astype(int)
x, y = det.geometry.x.values, det.geometry.y.values
det["x"], det["y"] = x, y
fp = gpd.GeoDataFrame(det.drop(columns="geometry"), geometry=[box(a - s * 500, b - t * 500, a + s * 500, b + t * 500) for a, b, s, t in zip(x, y, det.scan, det.track)], crs=27700)
fp["kind"] = "footprint"

# final perimeters: EMS delineation > EFFIS
eff = pyogrio.read_dataframe(os.path.join(FL, r"D1_EFFIS_burnt_areas\effis_burnt_areas_UK_EPSG27700.gpkg"))
eff["id"] = eff["id"].astype(str)
ems = []
for z in glob.glob(os.path.join(FL, r"D7_CEMS_rapid_mapping\EMSR*\*DEL_*.zip")):
    for m in zipfile.ZipFile(z).namelist():
        if re.search(r"observedEvent[A-Z]?_v\d+\.shp$", m):
            g = pyogrio.read_dataframe(f"/vsizip/{z}/{m}").to_crs(27700)
            ems.append(gpd.GeoDataFrame({"product": [os.path.basename(m)]}, geometry=[unary_union(g.geometry)], crs=27700))
ems = pd.concat(ems, ignore_index=True) if ems else gpd.GeoDataFrame(columns=["product", "geometry"], crs=27700)

rows, per = [], []
for e in ev.itertuples():
    d = fp[fp.event_id == e.event_id]
    hull = unary_union(d.geometry).convex_hull
    src, geom = None, None
    if isinstance(e.ems_products, str) and e.year >= 2026:   # EMS products on disk (EMSR895/897/904) are all 2026 activations;
        cand = ems[ems.geometry.intersects(hull.buffer(1000))]   # the source table matched them spatially only, so 2018 Saddleworth got Tintwistle 2026
        if len(cand): src, geom = "EMS " + ";".join(cand["product"]), unary_union(cand.geometry)
    if geom is None and isinstance(e.effis_ids, str):
        sel = eff[eff["id"].isin([s.strip() for s in re.split(r"[;, ]+", e.effis_ids) if s.strip()])]
        if len(sel): src, geom = "EFFIS " + ";".join(sel["id"]), unary_union(sel.geometry)
    if geom is not None:
        per.append({"event_id": e.event_id, "source": src, "area_ha": geom.area / 1e4, "geometry": geom})
    ext = unary_union([hull] + ([geom] if geom is not None else [])).buffer(BUF).bounds
    x0, y0 = np.floor(ext[0] / GRID) * GRID, np.floor(ext[1] / GRID) * GRID
    x1, y1 = np.ceil(ext[2] / GRID) * GRID, np.ceil(ext[3] / GRID) * GRID
    rows.append({"event_id": e.event_id, "perimeter_source": src.split()[0] if src else "none",
                 "dom_x0": x0, "dom_y0": y0, "dom_x1": x1, "dom_y1": y1,
                 "dom_nx": int((x1 - x0) / GRID), "dom_ny": int((y1 - y0) / GRID),
                 "t_end_h": d.t_h.max(), "first_det_utc": d.time_utc.min()})

out = ev.merge(pd.DataFrame(rows), on="event_id")
out.to_csv(os.path.join(OUT, "events_spread.csv"), index=False)
gp = os.path.join(OUT, "observations.gpkg")
if os.path.exists(gp): os.remove(gp)
pyogrio.write_dataframe(fp.drop(columns=["date"], errors="ignore"), gp, layer="detections")
if per: pyogrio.write_dataframe(gpd.GeoDataFrame(per, crs=27700), gp, layer="perimeters", promote_to_multi=True)

print(f"events {len(out)} | tiers {out.tier.value_counts().to_dict()} | zone {out.zone.value_counts().to_dict()}")
print(f"hold-out {int(out.holdout.sum())} | perimeters {out.perimeter_source.value_counts().to_dict()} | detections {len(fp)}")
print(f"domain cells (30 m): median {int((out.dom_nx * out.dom_ny).median()):,}, max {int((out.dom_nx * out.dom_ny).max()):,}")
