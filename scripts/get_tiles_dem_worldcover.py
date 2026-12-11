"""T5 Copernicus DEM GLO-30 (AWS open data, COG) and F2 ESA WorldCover 10 m 2020 v100 + 2021 v200 (AWS open data).
Selects only tiles that intersect the UK land outline (ONS BGC 2024) buffered by 2 km."""
import sys, os, math; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
import geopandas as gpd, requests
from shapely.geometry import box
R = r"D:\UCL_PHD\UK_Wildfire_Database"
uk = gpd.read_file(os.path.join(R, "00_boundaries", "Countries_December_2024_Boundaries_UK_BGC.gpkg")).to_crs(27700)
uk = uk.simplify(500).buffer(2000).to_crs(4326).geometry.make_valid()
from shapely.ops import unary_union
uk = unary_union(list(uk))

def hemi(v, pos, neg, w): return (pos if v >= 0 else neg) + f"{abs(v):0{w}d}"

# --- COP-DEM 1x1 deg tiles
tl = set(requests.get("https://copernicus-dem-30m.s3.amazonaws.com/tileList.txt", timeout=60).text.split())
dem = []
for lat in range(49, 61):
    for lon in range(-9, 2):
        if not box(lon, lat, lon+1, lat+1).intersects(uk): continue
        name = f"Copernicus_DSM_COG_10_{hemi(lat,'N','S',2)}_00_{hemi(lon,'E','W',3)}_00_DEM"
        if name in tl: dem.append(name)
print("COP-DEM tiles:", len(dem), flush=True)
for n in dem:
    download(f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif",
             os.path.join(R, "04_terrain", "T5_Copernicus_DEM_GLO30", "tiles", n + ".tif"), "T5", hash_=False)

# --- WorldCover 3x3 deg tiles (named by SW corner)
wc = []
for lat in range(48, 62, 3):
    for lon in range(-12, 3, 3):
        if box(lon, lat, lon+3, lat+3).intersects(uk): wc.append(f"{hemi(lat,'N','S',2)}{hemi(lon,'E','W',3)}")
print("WorldCover tiles:", wc, flush=True)
for t in wc:
    for yr, ver in [("2021", "v200"), ("2020", "v100")]:
        download(f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/{ver}/{yr}/map/ESA_WorldCover_10m_{yr}_{ver}_{t}_Map.tif",
                 os.path.join(R, "03_fuel_vegetation_soil", "F2_ESA_WorldCover", yr, f"ESA_WorldCover_10m_{yr}_{ver}_{t}_Map.tif"), "F2", hash_=False)
print("DONE tiles", flush=True)
