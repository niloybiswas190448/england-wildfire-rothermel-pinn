"""Phase-2 candidate evaluation events: VIIRS events with >= 3 detection days (2012-2026), joined to independent perimeters
(EFFIS, NatureScot, Copernicus EMS) and flagged for likely managed burning (muirburn season + small NatureScot polygons)."""
import os, glob, zipfile, warnings, pandas as pd, geopandas as gpd
warnings.filterwarnings("ignore")
R = r"D:\UCL_PHD\UK_Wildfire_Database\01_fire_labels"
ev = gpd.read_file(os.path.join(R, "D3_FIRMS_active_fire", "viirs_fire_events_UK_2012_2026.gpkg"))
ev = ev[ev.n_days >= 3].copy()
ns = gpd.read_file(os.path.join(R, "D11_NatureScot_wildfire_muirburn", "Scottish_Wildfire_and_Muirburn_Extents.gpkg")).to_crs(27700)
ns["MONTHYEAR"] = pd.to_datetime(ns.MONTHYEAR, errors="coerce").dt.tz_localize(None)
j = gpd.sjoin(ev[["event_id", "start", "geometry"]], ns[["NAME", "SOURCE", "MONTHYEAR", "AREA_HA", "geometry"]], predicate="intersects")
j = j[(j.MONTHYEAR - pd.to_datetime(j.start)).dt.days.abs() <= 45]
nsm = j.groupby("event_id").agg(naturescot_names=("NAME", lambda s: "; ".join(sorted(set(map(str, s))))[:200]),
                                naturescot_area_ha=("AREA_HA", "sum"), naturescot_n=("AREA_HA", "size"))
ems = []
for z in glob.glob(os.path.join(R, "D7_CEMS_rapid_mapping", "EMSR*", "*.zip")):
    for n in zipfile.ZipFile(z).namelist():
        if "observedEventA" in n and n.endswith((".shp", ".json", ".geojson")):
            try:
                g = gpd.read_file(f"/vsizip/{z}/{n}").to_crs(27700); g["ems_product"] = os.path.basename(n); ems.append(g[["ems_product", "geometry"]])
            except Exception as e: print("skip", n, e)
ems = gpd.GeoDataFrame(pd.concat(ems, ignore_index=True), crs=27700) if ems else None
if ems is not None:
    je = gpd.sjoin(ev[["event_id", "geometry"]], ems, predicate="intersects")
    emsm = je.groupby("event_id").agg(ems_products=("ems_product", lambda s: "; ".join(sorted(set(s)))[:250]))
else:
    emsm = pd.DataFrame(columns=["ems_products"])
ev = ev.set_index("event_id").join(nsm).join(emsm)
st = pd.to_datetime(ev.start)
ev["muirburn_season"] = ((st.dt.month >= 10) | (st.dt.month <= 4)) & ev.country.eq("Scotland")
ev["likely_managed_burn"] = ev.muirburn_season & (ev.hull_area_ha < 50) & ev.effis_ids.isna()
ev["has_independent_perimeter"] = ev.effis_ids.notna() | ev.naturescot_n.notna() | ev.ems_products.notna()
ev["regime"] = (st.dt.month.isin([6, 7, 8, 9])).map({True: "summer", False: "spring/other"}) + "_" + ev.country
out = os.path.join(R, "D3_FIRMS_active_fire", "phase2_candidate_events_ge3days.gpkg")
ev.reset_index().to_file(out, driver="GPKG"); ev.drop(columns="geometry").reset_index().to_csv(out.replace(".gpkg", ".csv"), index=False)
print("candidates:", len(ev), "| with independent perimeter:", int(ev.has_independent_perimeter.sum()),
      "| EMS-matched:", int(ev.ems_products.notna().sum()), "| NatureScot-matched:", int(ev.naturescot_n.notna().sum()),
      "| likely managed burns:", int(ev.likely_managed_burn.sum()))
print(ev.groupby("regime").size().to_string())
print("\nclean evaluation pool (independent perimeter & not likely managed):", int((ev.has_independent_perimeter & ~ev.likely_managed_burn).sum()))
