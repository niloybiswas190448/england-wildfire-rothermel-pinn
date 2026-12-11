"""Keep the parts of Scotland / Wales layers that fall inside the England study area (England + 5 km buffer), so
cross-border fires keep their peat / designation / burn-scar context after the national files are deleted.
Whole features intersecting the study area are kept (no geometry cutting). Output: <same folder>/<stem>_EnglandStudyArea_EPSG27700.gpkg
(england_cleanup_plan.py never deletes files whose name contains "EnglandStudyArea")."""
import os, glob, zipfile, geopandas as gpd, pyogrio
R = r"D:\UCL_PHD\UK_Wildfire_Database"
POLY = gpd.read_file(os.path.join(R, "00_boundaries", "england_study_area_5km_buffer_EPSG27700.gpkg"))

srcs = (glob.glob(os.path.join(R, "01_fire_labels", "D11_NatureScot_wildfire_muirburn", "*.gpkg"))
        + glob.glob(os.path.join(R, "03_fuel_vegetation_soil", "F4_peat_maps", "Scotland", "*.zip"))
        + glob.glob(os.path.join(R, "03_fuel_vegetation_soil", "F4_peat_maps", "Wales", "*.zip"))
        + glob.glob(os.path.join(R, "03_fuel_vegetation_soil", "F9_designations_access", "Scotland", "*.*"))
        + glob.glob(os.path.join(R, "03_fuel_vegetation_soil", "F9_designations_access", "Wales", "*.zip")))
for s in sorted(srcs):
    if "EnglandStudyArea" in s: continue
    if s.endswith(".zip"):
        inner = [n for n in zipfile.ZipFile(s).namelist() if n.lower().endswith((".shp", ".gpkg"))]
        if not inner: continue
        path = f"/vsizip/{s}/{inner[0]}"
    elif s.endswith(".gpkg"):
        path = s
    else:
        continue
    for lyr, _ in pyogrio.list_layers(path):
        crs = pyogrio.read_info(path, layer=lyr)["crs"]
        mask = POLY.to_crs(crs).geometry.iloc[0] if crs else POLY.geometry.iloc[0]
        g = pyogrio.read_dataframe(path, layer=lyr, mask=mask)
        stem = os.path.splitext(os.path.basename(s))[0] + ("" if len(pyogrio.list_layers(path)) == 1 else f"_{lyr}")
        if len(g) == 0:
            print(f"empty  {stem}", flush=True); continue
        g = g.to_crs(27700)
        out = os.path.join(os.path.dirname(s), f"{stem}_EnglandStudyArea_EPSG27700.gpkg")
        g.to_file(out, driver="GPKG")
        print(f"OK {len(g):>6} features  {os.path.relpath(out, R)}", flush=True)
print("DONE border clips", flush=True)
