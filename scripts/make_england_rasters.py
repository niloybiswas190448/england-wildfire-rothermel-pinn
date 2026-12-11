"""England study-area raster subsets (lossless: no resampling, no reprojection).

Study area = England (ONS Dec 2024 BGC) + 5 km buffer: 00_boundaries/england_study_area_5km_buffer_*.gpkg

* ESA WorldCover 2020 / 2021 and ETH canopy height: the 3x3-degree tiles share one 1/12000-degree grid aligned on integer
  degrees, so they are mosaicked on that same grid, cropped to the study-area bounds and masked to the buffered polygon
  (outside = nodata). Written block-wise (8192 px blocks) as tiled, ZSTD-compressed, sparse BigTIFFs; low RAM use.
* Copernicus DEM GLO-30: longitude spacing changes at 50 N (1" south, 1.5" north), so a mosaic would need resampling.
  Instead the original 1x1-degree tiles that intersect the study area are listed in england_tiles.txt; the rest are
  candidates for deletion (see 00_docs/ENGLAND_SCOPE.md).
Originals are NOT deleted by this script."""
import os, glob, math, time
import numpy as np, rasterio, geopandas as gpd
from rasterio.windows import Window, from_bounds, transform as win_transform, bounds as win_bounds
from rasterio.features import geometry_mask
from affine import Affine
from shapely.geometry import box

R = r"D:\UCL_PHD\UK_Wildfire_Database"
POLY = gpd.read_file(os.path.join(R, "00_boundaries", "england_study_area_5km_buffer_wgs84.gpkg")).geometry.iloc[0]
BLOCK = 8192

def mosaic_clip(tiles, out, predictor):
    srcs = [rasterio.open(t) for t in tiles]
    srcs = [s for s in srcs if box(*s.bounds).intersects(POLY)]
    s0 = srcs[0]; res = s0.res[0]; dtype = s0.dtypes[0]; nodata = s0.nodata
    minx, miny, maxx, maxy = POLY.bounds
    x0 = math.floor(minx / res) * res; y1 = math.ceil(maxy / res) * res
    W = math.ceil((maxx - x0) / res); H = math.ceil((y1 - miny) / res)
    T = Affine(res, 0, x0, 0, -res, y1)
    prof = dict(driver="GTiff", width=W, height=H, count=1, dtype=dtype, crs=s0.crs, transform=T, nodata=nodata,
                tiled=True, blockxsize=512, blockysize=512, compress="ZSTD", zstd_level=9, predictor=predictor,
                bigtiff="YES", sparse_ok=True)
    tmp = out + ".tmp"
    t0 = time.time(); written = 0
    with rasterio.open(tmp, "w", **prof) as dst:
        for r0 in range(0, H, BLOCK):
            for c0 in range(0, W, BLOCK):
                win = Window(c0, r0, min(BLOCK, W - c0), min(BLOCK, H - r0))
                wb = box(*win_bounds(win, T))
                if not wb.intersects(POLY): continue
                h, w = int(win.height), int(win.width)
                arr = np.full((h, w), nodata, dtype=dtype)
                for s in srcs:
                    ov = wb.intersection(box(*s.bounds))
                    if ov.is_empty or ov.area == 0: continue
                    sw = from_bounds(*ov.bounds, transform=s.transform).round_offsets().round_lengths()
                    dw = from_bounds(*ov.bounds, transform=T).round_offsets().round_lengths()
                    rr, cc = int(dw.row_off) - r0, int(dw.col_off) - c0
                    hh, ww = min(int(sw.height), h - rr), min(int(sw.width), w - cc)
                    if hh <= 0 or ww <= 0: continue
                    arr[rr:rr + hh, cc:cc + ww] = s.read(1, window=Window(sw.col_off, sw.row_off, ww, hh))
                inside = geometry_mask([POLY], out_shape=(h, w), transform=win_transform(win, T), invert=True)
                arr[~inside] = nodata
                if np.all(arr == nodata): continue
                dst.write(arr, 1, window=win); written += 1
    os.replace(tmp, out)
    for s in srcs: s.close()
    print(f"OK {os.path.basename(out)}: {W}x{H} px, {written} blocks, {os.path.getsize(out)/1e6:.0f} MB, "
          f"from {len(srcs)} tiles ({sum(os.path.getsize(t) for t in tiles)/1e6:.0f} MB of tiles), {time.time()-t0:.0f}s", flush=True)

def verify(out, tiles, n=400, seed=0):
    """Spot-check: random inside-polygon pixels must equal the source tile value exactly."""
    rng = np.random.default_rng(seed); bad = 0; checked = 0
    with rasterio.open(out) as d:
        minx, miny, maxx, maxy = POLY.bounds
        srcs = [rasterio.open(t) for t in tiles]
        while checked < n:
            x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
            v = next(d.sample([(x, y)]))[0]
            if v == d.nodata: continue
            for s in srcs:
                if s.bounds.left <= x < s.bounds.right and s.bounds.bottom < y <= s.bounds.top:
                    bad += int(next(s.sample([(x, y)]))[0] != v); checked += 1; break
        for s in srcs: s.close()
    print(f"   verify {os.path.basename(out)}: {checked} random pixels, {bad} mismatches", flush=True)
    return bad == 0

jobs = [("03_fuel_vegetation_soil/F2_ESA_WorldCover/2021", "ESA_WorldCover_10m_2021_v200_England_5kmbuf.tif", 1),
        ("03_fuel_vegetation_soil/F2_ESA_WorldCover/2020", "ESA_WorldCover_10m_2020_v100_England_5kmbuf.tif", 1),
        ("03_fuel_vegetation_soil/F11_canopy_height", "ETH_GlobalCanopyHeight_10m_2020_England_5kmbuf.tif", 2)]
for folder, name, pred in jobs:
    d = os.path.join(R, folder); out = os.path.join(d, name)
    tiles = sorted(t for t in glob.glob(os.path.join(d, "*_Map.tif")))
    if not os.path.exists(out): mosaic_clip(tiles, out, pred)
    verify(out, tiles)

# Copernicus DEM: list tiles intersecting the study area
dem = os.path.join(R, "04_terrain", "T5_Copernicus_DEM_GLO30", "tiles")
keep = []
for t in sorted(glob.glob(os.path.join(dem, "*.tif"))):
    with rasterio.open(t) as s:
        if box(*s.bounds).intersects(POLY): keep.append(os.path.basename(t))
open(os.path.join(dem, "england_tiles.txt"), "w").write("\n".join(keep) + "\n")
print(f"DEM: {len(keep)} of {len(glob.glob(os.path.join(dem, '*.tif')))} tiles intersect the England study area", flush=True)
print("DONE england rasters", flush=True)
