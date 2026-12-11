"""P3 + P4 (MANUSCRIPT_PLAN section 5): one 30 m British National Grid stack per spread event.

Bands of 08_spread_model/domains/event_<id>.tif (float32, nodata NaN):
 1 dem_m            Copernicus DEM GLO-30 (T5), bilinear
 2 slope_deg        from dem_m (central differences, 30 m)
 3 aspect_deg       downslope direction, degrees clockwise from north (0 = slope faces north)
 4 worldcover       ESA WorldCover 2021 v200 class (F2), mode
 5 canopy_h_m       ETH canopy height 2020 (F11), average
 6 peat_depth       England Peat Map peaty soil depth (F4, NE), average of 10 m cells
 7 nfi_type         NFI 2025 (F12): 0 not woodland, 1 broadleaved, 2 conifer, 3 mixed/young/other woodland
 8 fuel_prelim      preliminary spread fuel class (see FUEL below); replaced by Living England classes in p4
Leakage rule: every layer is dated before or at the start of the fire except WorldCover 2021 / canopy 2020 for
2012-2019 fires (state in the paper; land cover changes slowly at 30 m in these habitats).
"""
import os, re, glob, sys
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin
from rasterio.features import rasterize
from shapely.geometry import box

R = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
F = os.path.join(R, "03_fuel_vegetation_soil")
OUT = os.path.join(R, "08_spread_model", "domains"); os.makedirs(OUT, exist_ok=True)
WC = os.path.join(F, r"F2_ESA_WorldCover\2021\ESA_WorldCover_10m_2021_v200_England_5kmbuf.tif")
CH = os.path.join(F, r"F11_canopy_height\ETH_GlobalCanopyHeight_10m_2020_England_5kmbuf.tif")
PEAT = os.path.join(F, r"F4_peat_maps\England\England_Peat_Map_NE\England Peat Map Peaty Soil Depth\peaty_soil_depth.tif")
DEMT = glob.glob(os.path.join(R, r"04_terrain\T5_Copernicus_DEM_GLO30\tiles\*.tif"))
NAMES = ["dem_m", "slope_deg", "aspect_deg", "worldcover", "canopy_h_m", "peat_depth", "nfi_type", "fuel_prelim"]
NFI = {"Broadleaved": 1, "Conifer": 2, "Mixed mainly broadleaved": 3, "Mixed mainly conifer": 3, "Young trees": 3,
       "Coppice": 3, "Coppice with standards": 3, "Shrub": 3, "Assumed woodland": 3, "Low density": 3,
       "Felled": 3, "Ground prep": 3, "Cloud \\ shadow": 3, "Windblow": 3, "Uncertain": 3, "Failed": 3}
# preliminary fuel classes: 1 grass/herbaceous, 2 heath/shrub/moss, 3 bog (herbaceous/shrub/moss on peat >= 30 cm),
# 4 broadleaf/mixed woodland, 5 conifer woodland, 6 cropland, 0 non-burnable (built, bare, water, snow)


def tile_bounds(p):
    m = re.search(r"_([NS])(\d+)_00_([EW])(\d+)_00_DEM", os.path.basename(p))
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1); lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lon, lat, lon + 1, lat + 1


TB = {p: tile_bounds(p) for p in DEMT}


def warp(src_path, dst, tr, how, band=1):
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, band), dst, dst_transform=tr, dst_crs="EPSG:27700", dst_nodata=np.nan,
                  resampling=how, src_nodata=s.nodata)
    return dst


def nfi_subset(ev):
    """Woodland polygons that touch any event domain (read part by part to stay inside 8 GB RAM)."""
    cache = os.path.join(OUT, "_nfi_subset.gpkg")
    if os.path.exists(cache): return gpd.read_file(cache)
    boxes = gpd.GeoSeries([box(*r) for r in ev[["dom_x0", "dom_y0", "dom_x1", "dom_y1"]].values], crs=27700)
    keep = []
    for p in sorted(glob.glob(os.path.join(F, r"F12_NFI_woodland\England_NFI_2025\part-*.parquet"))):
        g = gpd.read_parquet(p, columns=["CATEGORY", "IFT_IOA", "geometry"])
        hit = np.unique(g.sindex.query(boxes, predicate="intersects")[1])
        keep.append(g.iloc[hit][g.iloc[hit].CATEGORY == "Woodland"]); del g
    s = pd.concat(keep, ignore_index=True).set_crs(27700, allow_override=True)
    s.to_file(cache, driver="GPKG"); return s


def build(e, nfi):
    dst_p = os.path.join(OUT, f"event_{e.event_id}.tif")
    if os.path.exists(dst_p): return "skip"
    ny, nx = int(e.dom_ny), int(e.dom_nx); tr = from_origin(e.dom_x0, e.dom_y1, 30, 30)
    stack = np.full((8, ny, nx), np.nan, np.float32)
    # DEM: mosaic every intersecting 1 deg tile into the 30 m grid
    wb = transform_bounds("EPSG:27700", "EPSG:4326", e.dom_x0, e.dom_y0, e.dom_x1, e.dom_y1)
    for p, (a, b, c, d) in TB.items():
        if a < wb[2] and c > wb[0] and b < wb[3] and d > wb[1]:
            tmp = warp(p, np.full((ny, nx), np.nan, np.float32), tr, Resampling.bilinear)
            stack[0] = np.where(np.isnan(stack[0]), tmp, stack[0])
    gy, gx = np.gradient(stack[0], 30.0)                       # rows run north -> south
    dzdx, dzdy = gx, -gy                                       # east and north components of the gradient
    stack[1] = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    stack[2] = (np.degrees(np.arctan2(-dzdx, -dzdy)) + 360) % 360   # direction the slope faces (downhill)
    stack[3] = warp(WC, np.full((ny, nx), np.nan, np.float32), tr, Resampling.mode)
    stack[4] = warp(CH, np.full((ny, nx), np.nan, np.float32), tr, Resampling.average)
    stack[5] = warp(PEAT, np.full((ny, nx), np.nan, np.float32), tr, Resampling.average)
    sub = nfi[nfi.intersects(box(e.dom_x0, e.dom_y0, e.dom_x1, e.dom_y1))]
    stack[6] = rasterize(((g, NFI.get(t, 3)) for g, t in zip(sub.geometry, sub.IFT_IOA)), out_shape=(ny, nx), transform=tr,
                         fill=0, dtype="float32") if len(sub) else 0
    wc, peat, nt = stack[3], np.nan_to_num(stack[5]), stack[6]
    fuel = np.select([np.isin(wc, [50, 60, 70, 80]), nt == 2, (nt == 1) | (nt == 3) | (wc == 10),
                      np.isin(wc, [20, 30, 90, 100]) & (peat >= 30), wc == 40, np.isin(wc, [20, 100]), np.isin(wc, [30, 90])],
                     [0, 5, 4, 3, 6, 2, 1], default=1)
    stack[7] = np.where(np.isnan(wc), np.nan, fuel)
    prof = dict(driver="GTiff", height=ny, width=nx, count=8, dtype="float32", crs="EPSG:27700", transform=tr,
                nodata=np.nan, compress="deflate", predictor=3, tiled=True)
    with rasterio.open(dst_p, "w", **prof) as d:
        d.write(stack)
        for i, n in enumerate(NAMES, 1): d.set_band_description(i, n)
    f = stack[7][~np.isnan(stack[7])].astype(int)
    return f"dem {np.nanmin(stack[0]):.0f}-{np.nanmax(stack[0]):.0f} m | fuel " + " ".join(f"{k}:{(f == k).mean():.0%}" for k in range(7) if (f == k).any())


if __name__ == "__main__":
    ev = pd.read_csv(os.path.join(R, r"08_spread_model\events\events_spread.csv"))
    if len(sys.argv) > 1: ev = ev[ev.event_id.isin([int(a) for a in sys.argv[1:]])]
    nfi = nfi_subset(pd.read_csv(os.path.join(R, r"08_spread_model\events\events_spread.csv")))
    print(f"NFI woodland polygons in event domains: {len(nfi):,}", flush=True)
    for e in ev.itertuples():
        print(e.event_id, e.tier, e.zone, build(e, nfi), flush=True)
