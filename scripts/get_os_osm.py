"""H1 Ordnance Survey OpenData (OS Downloads API, no key needed for open products) and T4 OS Terrain 50.
Files kept zipped; read with GDAL /vsizip/."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
R = r"D:\UCL_PHD\UK_Wildfire_Database"
H1 = os.path.join(R, "05_human_exposure", "H1_OS_open_data")
os_files = [
    ("Terrain50", "terr50_gagg_gb.zip", os.path.join(R, "04_terrain", "T4_OS_Terrain50"), "T4"),
    ("OpenRoads", "oproad_gpkg_gb.zip", H1, "H1"),
    ("OpenGreenspace", "opgrsp_gpkg_gb.zip", H1, "H1"),
    ("OpenRivers", "oprvrs_gpkg_gb.zip", H1, "H1"),
    ("BuiltUpAreas", "OS_Open_Built_Up_Areas_GeoPackage.zip", H1, "H1"),
    ("OpenMapLocal", "opmplc_gpkg_gb.zip", H1, "H1"),
]
for prod, fn, out, did in os_files:
    download(f"https://api.os.uk/downloads/v1/products/{prod}/downloads?area=GB&fileName={fn}&redirect", 
             os.path.join(out, fn), did, retries=15, timeout=600, note=f"OS {prod}")
# H2 OpenStreetMap moved to get_osm.py (pinned dated snapshot + MD5 check).
print("DONE os_osm", flush=True)
