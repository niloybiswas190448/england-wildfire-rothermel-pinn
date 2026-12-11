"""UK country boundaries, ONS Open Geography Portal (Dec 2024), via ArcGIS Hub packaged download.
BGC = generalised (20 m) clipped to coastline; BFC = full resolution clipped. Also writes a WGS84 dissolved outline."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
import geopandas as gpd
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\00_boundaries"
items = {"BGC": "0139831c7166457ab1f7b3ab1f919cba", "BFC": "d4f6b6bdf58a45b093c0c189bdf92e9d"}
for kind, iid in items.items():
    dest = os.path.join(OUT, f"Countries_December_2024_Boundaries_UK_{kind}.gpkg")
    download(f"https://hub.arcgis.com/api/download/v1/items/{iid}/geoPackage?redirect=true&layers=0", dest, "BOUNDARY", timeout=600)
    g = gpd.read_file(dest)
    print(kind, g.crs.to_epsg(), len(g), g["CTRY24NM"].tolist(), g.total_bounds.round(0), "valid:", g.is_valid.all())
    g.dissolve().to_crs(4326).to_file(os.path.join(OUT, f"uk_outline_2024_{kind}_wgs84.gpkg"), driver="GPKG")
