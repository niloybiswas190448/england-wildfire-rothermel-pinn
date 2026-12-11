"""England evaluation events (study area = England + 5 km buffer).

From the UK VIIRS fire-event inventory: events whose hull centroid is in the England study area, tagged with
 * elevation of the centroid (Copernicus DEM GLO-30 tiles, nearest pixel) -> upland (>= 250 m) / lowland
 * season: spring (Feb-May) / summer (Jun-Sep) / other
 * independent perimeter: EFFIS / NatureScot / Copernicus EMS match (from phase2_candidate_events_ge3days)
 * Sentinel-2 era (start >= 2016-01-01): perimeter can be derived from S2 dNBR in phase 2 when no independent one exists.
Writes 01_fire_labels/D3_FIRMS_active_fire/england_events_ge2days.{gpkg,csv}"""
import os, glob, numpy as np, pandas as pd, geopandas as gpd, rasterio, shapely
R = r"D:\UCL_PHD\UK_Wildfire_Database"
D3 = os.path.join(R, "01_fire_labels", "D3_FIRMS_active_fire")
poly = gpd.read_file(os.path.join(R, "00_boundaries", "england_study_area_5km_buffer_EPSG27700.gpkg")).geometry.iloc[0]

ev = gpd.read_file(os.path.join(D3, "viirs_fire_events_UK_2012_2026.gpkg"))
ev = ev[ev.n_days >= 2].copy()
c = ev.geometry.centroid
ev = ev[shapely.contains_xy(poly, c.x, c.y)].copy()

cand = pd.read_csv(os.path.join(D3, "phase2_candidate_events_ge3days.csv"))
cols = ["event_id", "naturescot_n", "ems_products", "has_independent_perimeter", "likely_managed_burn"]
ev = ev.merge(cand[cols], on="event_id", how="left")
ev["has_independent_perimeter"] = ev.has_independent_perimeter.fillna(False).astype(bool) | ev.effis_ids.notna()

# elevation at centroid from COP-DEM tiles (EPSG:4326)
cw = ev.geometry.centroid.to_crs(4326)
elev = np.full(len(ev), np.nan)
for t in glob.glob(os.path.join(R, "04_terrain", "T5_Copernicus_DEM_GLO30", "tiles", "*.tif")):
    with rasterio.open(t) as s:
        b = s.bounds; m = (cw.x >= b.left) & (cw.x < b.right) & (cw.y > b.bottom) & (cw.y <= b.top)
        if m.any(): elev[m.values] = [v[0] for v in s.sample(list(zip(cw.x[m], cw.y[m])))]
ev["elev_m"] = elev.round(0)
ev["terrain"] = np.where(ev.elev_m >= 250, "upland", "lowland")
mon = pd.to_datetime(ev.start).dt.month
ev["season"] = np.select([mon.between(2, 5), mon.between(6, 9)], ["spring", "summer"], "other")
ev["regime"] = ev.terrain + "_" + ev.season
ev["s2_era"] = pd.to_datetime(ev.start) >= "2016-01-01"

out = os.path.join(D3, "england_events_ge2days.gpkg")
ev.to_file(out, driver="GPKG"); ev.drop(columns="geometry").to_csv(out.replace(".gpkg", ".csv"), index=False)

g3 = ev[ev.n_days >= 3]
print("England events >=2 days:", len(ev), "| >=3 days:", len(g3))
print(">=3 days with independent perimeter:", int(g3.has_independent_perimeter.sum()))
print(">=3 days in Sentinel-2 era (2016+):", int(g3.s2_era.sum()), "| >=2 days S2 era:", int(ev.s2_era.sum()))
print("\n>=3-day events by regime:\n" + g3.regime.value_counts().to_string())
print("\n>=2-day S2-era events by regime:\n" + ev[ev.s2_era].regime.value_counts().to_string())
print("\nlargest England events:\n" + g3.sort_values("hull_area_ha", ascending=False)[["event_id", "start", "n_days", "hull_area_ha", "elev_m", "regime", "has_independent_perimeter"]].head(8).to_string(index=False))
