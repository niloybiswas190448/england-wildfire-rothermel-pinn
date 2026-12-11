"""D10 MODIS MCD64A1 v6.1 monthly burned area (500 m), via Microsoft Planetary Computer STAC (anonymous SAS token).
UK tiles h17v02, h17v03, h18v03, h17v04 mosaicked per month for Burn_Date, Burn_Date_Uncertainty, QA,
cropped to the UK bounding box in the NATIVE MODIS sinusoidal grid (no resampling). One 3-band int16 GeoTIFF per month.
Burn_Date codes: 1-366 day of burn, 0 unburned, -1 unmapped, -2 water; fill -32768."""
import os, csv, rasterio, pystac_client, planetary_computer
from concurrent.futures import ThreadPoolExecutor
from rasterio.merge import merge
from rasterio.warp import transform_bounds
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                  VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3")
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\01_fire_labels\D10_MCD64A1_burned_area\monthly_UK_sinusoidal"
os.makedirs(OUT, exist_ok=True)
BBOX = [-8.8, 49.8, 2.0, 61.0]; TILES = ("h17v02", "h17v03", "h18v03", "h17v04")
BANDS = ["Burn_Date", "Burn_Date_Uncertainty", "QA"]
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
items = [i for i in cat.search(collections=["modis-64A1-061"], bbox=BBOX, datetime="2000-01-01/2026-12-31").items() if any(t in i.id for t in TILES)]
months = {}
for it in items: months.setdefault(it.properties["start_datetime"][:7], []).append(it)
print(len(items), "items,", len(months), "months", min(months), "->", max(months), flush=True)
with rasterio.open(planetary_computer.sign(items[0]).assets["Burn_Date"].href) as s0:
    SIN = s0.crs; SB = transform_bounds("EPSG:4326", SIN, *BBOX, densify_pts=50)
def do(m):
    dest = os.path.join(OUT, f"MCD64A1_UK_{m}.tif")
    if os.path.exists(dest): return m, None
    its = [planetary_computer.sign(i) for i in months[m]]
    with rasterio.Env():
        stack = []
        for b in BANDS:
            srcs = [rasterio.open(i.assets[b].href) for i in its]
            arr, tr = merge(srcs, bounds=SB, nodata=-32768, dtype="int16"); [s.close() for s in srcs]
            stack.append(arr[0])
        prof = dict(driver="GTiff", height=stack[0].shape[0], width=stack[0].shape[1], count=3, dtype="int16", crs=SIN,
                    transform=tr, compress="deflate", predictor=2, tiled=True, nodata=-32768)
        with rasterio.open(dest + ".tmp.tif", "w", **prof) as dst:
            for k, (b, a) in enumerate(zip(BANDS, stack), 1): dst.write(a, k); dst.set_band_description(k, b)
    os.replace(dest + ".tmp.tif", dest)
    return m, int((stack[0] > 0).sum())
rows = []
with ThreadPoolExecutor(8) as ex:
    for m, n in ex.map(do, sorted(months)):
        rows.append([m, n]); print(m, "burned pixels in bbox:", n, flush=True)
with open(os.path.join(OUT, "..", "monthly_burned_pixel_summary_bbox.csv"), "w", newline="") as f:
    csv.writer(f).writerows([["month", "burned_pixels_bbox_incl_IE_FR_edges"]] + rows)
print("DONE mcd64a1", flush=True)
