"""D1 EFFIS burnt-area perimeters: UK subset (COUNTRY == 'UK') of the user's EFFIS download (modis.ba.poly, 2026-11-06 snapshot),
written to GeoPackage in EPSG:27700 with area recomputed in BNG."""
import geopandas as gpd, pandas as pd, os
SRC = r"<RAW_DOWNLOADS>\effis_layer\effis_layer\modis.ba.poly.shp"
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\01_fire_labels\D1_EFFIS_burnt_areas"
g = gpd.read_file(SRC, where="COUNTRY = 'UK'")
g = g.to_crs(27700)
g["area_ha_bng"] = g.area / 1e4
g["year"] = pd.to_datetime(g["FIREDATE"], errors="coerce").dt.year
g.to_file(os.path.join(OUT, "effis_burnt_areas_UK_EPSG27700.gpkg"), driver="GPKG")
print(len(g), "UK polygons; CLASS:", g["CLASS"].value_counts().to_dict())
print(g.groupby("year").agg(n=("id","size"), ha=("area_ha_bng","sum"), max_ha=("area_ha_bng","max")).round(0).to_string())
print(g.sort_values("area_ha_bng", ascending=False)[["FIREDATE","FINALDATE","PROVINCE","COMMUNE","area_ha_bng"]].head(25).to_string())
