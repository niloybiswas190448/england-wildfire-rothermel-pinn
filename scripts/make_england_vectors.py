"""England study-area vector subsets -> ZSTD GeoParquet (EPSG:27700), streamed in Arrow batches (low RAM).

Rule: a feature is kept if its point-on-surface lies inside England (ONS Dec 2024 BGC) + 5 km buffer.
Output: one folder per layer holding part-NNNN.parquet files; read with geopandas.read_parquet(<folder>).
Originals are NOT deleted by this script (see 00_docs/ENGLAND_SCOPE.md).

Usage: python make_england_vectors.py osm|roads|oml|nfi [...]"""
import os, sys, glob, time, zipfile
import numpy as np, pandas as pd, geopandas as gpd, shapely, pyarrow as pa, pyogrio

R = r"D:\UCL_PHD\UK_Wildfire_Database"
POLY = gpd.read_file(os.path.join(R, "00_boundaries", "england_study_area_5km_buffer_EPSG27700.gpkg")).geometry.iloc[0]
shapely.prepare(POLY)
BBOX_BNG = tuple(POLY.bounds)
BBOX_WGS = tuple(gpd.read_file(os.path.join(R, "00_boundaries", "england_study_area_5km_buffer_wgs84.gpkg")).total_bounds)
TMP = os.path.join(os.environ.get("TEMP", "."), "ogr_tmp"); os.makedirs(TMP, exist_ok=True)
pyogrio.set_gdal_config_options({"CPL_TMPDIR": TMP, "OSM_MAX_TMPFILE_SIZE": "512"})

def extract(src, layer, out_dir, bbox, where=None, columns=None, batch=100_000):
    os.makedirs(out_dir, exist_ok=True)
    if glob.glob(os.path.join(out_dir, "_SUCCESS")):
        print("skip (done)", out_dir, flush=True); return
    for f in glob.glob(os.path.join(out_dir, "*.parquet")): os.remove(f)
    t0 = time.time(); n_in = n_out = part = 0
    with pyogrio.open_arrow(src, layer=layer, where=where, bbox=bbox, columns=columns, batch_size=batch, use_pyarrow=True) as (meta, reader):
        gname = meta.get("geometry_name") or "wkb_geometry"; crs = meta["crs"]
        for b in reader:
            t = pa.Table.from_batches([b]); n_in += t.num_rows
            col = t.column(gname)
            if hasattr(col.type, "storage_type"): col = pa.chunked_array([c.storage for c in col.chunks])
            geoms = shapely.from_wkb(col.to_numpy(zero_copy_only=False), on_invalid="ignore")
            g = gpd.GeoDataFrame(t.drop_columns([gname]).to_pandas(), geometry=geoms, crs=crs)
            if g.crs is None or g.crs.to_epsg() != 27700: g = g.to_crs(27700)
            with np.errstate(all="ignore"):
                try: p = shapely.point_on_surface(g.geometry.values)
                except Exception: p = shapely.centroid(g.geometry.values)
            keep = shapely.contains_xy(POLY, shapely.get_x(p), shapely.get_y(p))
            g = g[keep]
            if len(g):
                for c in g.columns:
                    if c != "geometry" and g[c].dtype == object: g[c] = g[c].astype("string")
                g.to_parquet(os.path.join(out_dir, f"part-{part:04d}.parquet"), compression="zstd", index=False)
                part += 1; n_out += len(g)
    open(os.path.join(out_dir, "_SUCCESS"), "w").write(f"source={src}\nlayer={layer}\nwhere={where}\nread={n_in}\nkept={n_out}\n")
    size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(out_dir, "*.parquet")))
    print(f"OK {os.path.relpath(out_dir, R)}: read {n_in:,} kept {n_out:,} -> {size/1e6:.0f} MB in {part} parts, {time.time()-t0:.0f}s", flush=True)

def zipped(z, ext):
    return [n for n in zipfile.ZipFile(z).namelist() if n.lower().endswith(ext)]

job = sys.argv[1:] or ["osm", "roads", "nfi", "oml"]

if "osm" in job:
    src = glob.glob(os.path.join(R, "05_human_exposure", "H2_OpenStreetMap", "*.osm.pbf"))[0]
    out = os.path.join(R, "05_human_exposure", "H2_OpenStreetMap", "England_" + os.path.basename(src).replace(".osm.pbf", ""))
    extract(src, "lines", os.path.join(out, "paths_tracks"), BBOX_WGS,
            where="highway IN ('track','path','footway','bridleway','cycleway')",
            columns=["osm_id", "name", "highway", "other_tags"])
    extract(src, "multipolygons", os.path.join(out, "fire_relevant_areas"), BBOX_WGS,
            where=("landuse IN ('military','forest','grass','meadow','recreation_ground','village_green') "
                   "OR \"natural\" IN ('heath','scrub','grassland','moor','fell','wetland','wood','bare_rock') "
                   "OR leisure IN ('nature_reserve','park','common') OR military IS NOT NULL "
                   "OR amenity = 'parking' OR tourism IN ('camp_site','caravan_site','picnic_site')"),
            columns=["osm_id", "osm_way_id", "name", "landuse", "natural", "leisure", "military", "amenity", "tourism", "other_tags"])
    pts = ["\"tourism\"=>\"camp_site\"", "\"tourism\"=>\"picnic_site\"", "\"tourism\"=>\"caravan_site\"", "\"amenity\"=>\"bbq\"",
           "\"leisure\"=>\"firepit\"", "\"amenity\"=>\"parking\"", "\"military\"=>"]
    extract(src, "points", os.path.join(out, "fire_relevant_points"), BBOX_WGS,
            where=" OR ".join(f"other_tags LIKE '%{p}%'" for p in pts), columns=["osm_id", "name", "other_tags"])

def unpacked(z):
    """Deflated GeoPackages are very slow through /vsizip/ (random SQLite page access); unpack to a temp folder on D:."""
    import shutil
    g = zipped(z, ".gpkg")[0]; dst = os.path.join(R, "_tmp_extract", os.path.basename(g))
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with zipfile.ZipFile(z) as zf, zf.open(g) as fi, open(dst + ".part", "wb") as fo: shutil.copyfileobj(fi, fo, 64 << 20)
        os.replace(dst + ".part", dst)
    return dst

def cleanup(path):
    if os.path.exists(path): os.remove(path)
    d = os.path.dirname(path)
    if os.path.isdir(d) and not os.listdir(d): os.rmdir(d)

if "roads" in job:
    z = os.path.join(R, "05_human_exposure", "H1_OS_open_data", "oproad_gpkg_gb.zip"); g = unpacked(z)
    for lyr in ["road_link", "motorway_junction"]:
        extract(g, lyr, os.path.join(R, "05_human_exposure", "H1_OS_open_data", "England_OS_OpenRoads", lyr), None)
    cleanup(g)

if "nfi" in job:
    z = glob.glob(os.path.join(R, "03_fuel_vegetation_soil", "F12_NFI_woodland", "NFI_GB_2025*.zip"))[0]; s = zipped(z, ".shp")[0]
    extract(f"/vsizip/{z}/{s}", None, os.path.join(R, "03_fuel_vegetation_soil", "F12_NFI_woodland", "England_NFI_2025"), None)

if "oml" in job:
    z = os.path.join(R, "05_human_exposure", "H1_OS_open_data", "opmplc_gpkg_gb.zip"); g = unpacked(z)
    wanted = {"building", "importantbuilding", "functionalsite", "woodland", "surfacewaterarea", "glasshouse",
              "electricitytransmissionline", "railwaytrack"}   # compared without underscores (OS names: important_building, ...)
    layers = [l for l, _ in pyogrio.list_layers(g)]; print("OpenMap Local layers:", layers, flush=True)
    for lyr in layers:
        if lyr.lower().replace("_", "") in wanted:
            extract(g, lyr, os.path.join(R, "05_human_exposure", "H1_OS_open_data", "England_OS_OpenMapLocal", lyr), None)
    cleanup(g)
print("DONE england vectors", job, flush=True)
