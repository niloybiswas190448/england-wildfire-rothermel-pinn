"""Extras verified 2026-12-08:
D1  EFFIS burnt areas: fresh UK-only pull via public WFS (supersedes the 2026-11-06 snapshot for recent months)
D2  GWIS (JRC): GlobFire 2002-2025 (NEW 2026 release, MCD64A1 C6.1, new IDs - do NOT mix with the 2019 GlobFire);
    each global yearly gpkg.gz is streamed, UK-window subset kept, global file deleted.
    Plus country/admin-1 burned-area tables (MCD64A1 2002-2025; MVP64 2013-2025) and GFAS country emissions 2003-2025.
F10 FirEUrisk European fuel map v2.0 (1 km; Scott & Burgan crosswalk = Table 5 of Aragoneses et al. 2023 ESSD 15:1287)
F11 ETH Global Canopy Height 10 m 2020 (Lang et al. 2023), 3x3 deg tiles intersecting the UK
S3  Next Day Wildfire Spread (Huot et al. 2022) Hugging Face Zarr mirror (train/eval/test)
S4  MTBS perimeters + fire occurrence points (US)
S2  WildfireSpreadTS documentation only (48 GB archive needs external storage; see remote_zip.py for per-year extraction)"""
import sys, os, gzip, shutil, tempfile; sys.path.insert(0, os.path.dirname(__file__))
from dl import download, _log
import geopandas as gpd, datetime
from shapely.geometry import box
R = r"D:\UCL_PHD\UK_Wildfire_Database"; P = lambda *a: os.path.join(R, *a)
TMP = os.path.join(os.environ.get("TEMP", "."), "tmp_globfire"); os.makedirs(TMP, exist_ok=True)
# D1 EFFIS WFS UK refresh
download("https://maps.effis.emergency.copernicus.eu/effis?service=WFS&request=GetFeature&typename=ms:modis.ba.poly&version=1.1.0&outputformat=SHAPEZIP"
         "&FILTER=%3CFilter%3E%3CPropertyIsEqualTo%3E%3CPropertyName%3ECOUNTRY%3C/PropertyName%3E%3CLiteral%3EUK%3C/Literal%3E%3C/PropertyIsEqualTo%3E%3C/Filter%3E",
         P("01_fire_labels","D1_EFFIS_burnt_areas", f"effis_wfs_UK_{datetime.date.today():%Y%m%d}.zip"), "D1", timeout=600)
# D2 GWIS tables
G = "https://data.effis.emergency.copernicus.eu/apps/country.profile/"
for fn in ["MCD64A1_burned_area_full_dataset_2002_2025.zip", "MVP64_burned_area_full_dataset_2013_2025.zip", "emission_gfas_full_2003_2025.zip", "GF_README.txt"]:
    download(G + fn, P("01_fire_labels","D2_GWIS", fn), "D2", timeout=600)
# F10, S2 docs, S4
download("https://edatos.consorciomadrono.es/api/access/datafile/9603", P("03_fuel_vegetation_soil","F10_European_fuel_map","FirEUrisk_Europe_fuel_map.tif"), "F10")
download("https://zenodo.org/records/8006177/files/WildfireSpreadTS_Documentation.pdf?download=1", P("06_source_regimes","S2_WildfireSpreadTS","WildfireSpreadTS_Documentation.pdf"), "S2")
MT = "https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/MTBS_Fire/data/composite_data/"
download(MT + "burned_area_extent_shapefile/mtbs_perimeter_data.zip", P("06_source_regimes","S4_MTBS","mtbs_perimeter_data.zip"), "S4", timeout=900)
download(MT + "fod_pt_shapefile/mtbs_fod_pts_data.zip", P("06_source_regimes","S4_MTBS","mtbs_fod_pts_data.zip"), "S4")
# S3 NDWS (HF zarr zips)
import requests
files = requests.get("https://huggingface.co/api/datasets/TheRootOf3/next-day-wildfire-spread/tree/main?recursive=true", timeout=60).json()
for f in files:
    if f.get("type") == "file":
        download(f"https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread/resolve/main/{f['path']}",
                 P("06_source_regimes","S3_NextDayWildfireSpread", *f["path"].split("/")), "S3", timeout=900)
# F11 ETH canopy height tiles intersecting the UK
uk = gpd.read_file(P("00_boundaries","uk_outline_2024_BGC_wgs84.gpkg")).geometry.iloc[0].simplify(0.01)
for lat in range(48, 61, 3):
    for lon in range(-9, 3, 3):
        if not box(lon, lat, lon + 3, lat + 3).intersects(uk): continue
        t = f"N{lat:02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
        download(f"https://libdrive.ethz.ch/public.php/dav/files/cO8or7iOe5dT2Rt/3deg_cogs/ETH_GlobalCanopyHeight_10m_2020_{t}_Map.tif",
                 P("03_fuel_vegetation_soil","F11_canopy_height", f"ETH_GlobalCanopyHeight_10m_2020_{t}_Map.tif"), "F11", timeout=900, hash_=False)
# D2 GlobFire yearly: stream, subset to UK window, delete global copy
out = P("01_fire_labels","D2_GWIS","GlobFire_2026release_UK"); os.makedirs(out, exist_ok=True)
for y in range(2002, 2026):
    dst = os.path.join(out, f"globfire_{y}_UK.gpkg")
    if os.path.exists(dst): continue
    gz = download(G + f"globfire_{y}.gpkg.gz", os.path.join(TMP, f"globfire_{y}.gpkg.gz"), "D2", timeout=900, hash_=False)
    if not gz: continue
    raw = gz[:-3]
    with gzip.open(gz, "rb") as fi, open(raw, "wb") as fo: shutil.copyfileobj(fi, fo, 16 << 20)
    os.remove(gz)
    import pyogrio
    for lyr in [l[0] for l in pyogrio.list_layers(raw)]:
        g = gpd.read_file(raw, layer=lyr, bbox=(-8.8, 49.8, 2.0, 61.0))
        g.to_file(dst, layer=lyr, driver="GPKG")
        print(y, lyr, len(g), "features in UK window", flush=True)
    os.remove(raw)
    _log([datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "D2", G + f"globfire_{y}.gpkg.gz", dst, os.path.getsize(dst), "", "OK", "UK-window subset (bbox -8.8,49.8,2.0,61.0) of global file"])
print("DONE extras", flush=True)
