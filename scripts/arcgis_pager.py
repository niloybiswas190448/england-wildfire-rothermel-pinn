"""Page through an ArcGIS FeatureServer layer (f=geojson, WGS84) and save as GeoPackage in a target CRS.
python arcgis_pager.py <layer_url> <out.gpkg> [epsg] [max_offset_deg] [dataset_id]"""
import sys, os, json, time, requests, datetime, geopandas as gpd, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from dl import _log
def fetch(layer, out, epsg=27700, offset=None, did=""):
    meta = requests.get(layer, params={"f": "json"}, timeout=60).json()
    step = min(meta.get("maxRecordCount", 1000), 2000)
    n = requests.get(layer + "/query", params={"where": "1=1", "returnCountOnly": "true", "f": "json"}, timeout=60).json()["count"]
    frames = []
    for off in range(0, n, step):
        p = {"where": "1=1", "outFields": "*", "f": "geojson", "resultOffset": off, "resultRecordCount": step, "orderByFields": meta.get("objectIdField", "OBJECTID")}
        if offset: p["maxAllowableOffset"] = offset
        for t in range(6):
            try:
                gj = requests.get(layer + "/query", params=p, timeout=300).json(); break
            except Exception as e:
                time.sleep(10 * (t + 1))
        frames.append(gpd.GeoDataFrame.from_features(gj["features"], crs=4326))
        print(f"  {off + len(gj['features'])}/{n}", flush=True)
    g = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326).to_crs(epsg)
    g["geometry"] = g.geometry.make_valid()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    g.to_file(out, driver="GPKG")
    _log([datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), did, layer, out, os.path.getsize(out), "", "OK" if len(g) == n else f"COUNT_MISMATCH {len(g)}/{n}", f"ArcGIS paged export offset={offset}"])
    print("OK", len(g), "features ->", out, flush=True)
if __name__ == "__main__":
    a = sys.argv
    fetch(a[1], a[2], int(a[3]) if len(a) > 3 else 27700, float(a[4]) if len(a) > 4 and a[4] != "none" else None, a[5] if len(a) > 5 else "")
