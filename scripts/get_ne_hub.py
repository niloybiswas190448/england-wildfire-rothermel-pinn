"""Fallback for F13/F14 when the Defra Data Services Platform zips fail.

The DSP server (environment.data.gov.uk/api/file/download) cuts every transfer at ~1.08-1.09 GB and ignores
Range, so the 1.11 GB (Living England) and 1.21 GB (PHI) zips can never complete (tried 3x each, 2026-12-09).
Same data, from Natural England's own ArcGIS Online services (org JJzESW51TqeY9uat, OGL):

F13  Living England Phase 4: the ArcGIS Hub GeoPackage export of item b3069e7cb3084732b92478b3db51b9c6
     (owner Opendata_NE). Served from Azure blob with Range, so the 7.6 GB file resumes after drops.
     Validated by feature count == live FeatureServer count.
F14  Priority Habitats Inventory (England): paged from the FeatureServer (2000 OBJECTIDs per request,
     outSR 27700) straight into a GeoPackage; resumes from MAX(OBJECTID) after a restart.
     Validated by feature count == live FeatureServer count.

usage: python get_ne_hub.py [F13] [F14]      (default both)
"""
import os, sys, time, json, datetime
import requests, pyogrio, geopandas as gpd
from dl import download, _log

R = r"D:\UCL_PHD\UK_Wildfire_Database\03_fuel_vegetation_soil"
ORG = "https://services.arcgis.com/JJzESW51TqeY9uat/arcgis/rest/services"
LE_ITEM, LE_FS = "b3069e7cb3084732b92478b3db51b9c6", ORG + "/Living_England_Habitat_Map_Phase4/FeatureServer/0"
PHI_FS = ORG + "/Priority_Habitats_Inventory_England/FeatureServer/0"
S = requests.Session()


def jget(url, params, tries=8):
    for k in range(tries):
        try:
            r = S.get(url, params=params, timeout=180); r.raise_for_status(); j = r.json()
            if "error" in j: raise RuntimeError(j["error"])
            return j
        except Exception as e:
            print(f"  request failed ({e}); retry {k + 1}/{tries}", flush=True); time.sleep(min(600, 30 * 2 ** k))
    sys.exit(f"GAVE UP {url}")


def count(fs):
    return jget(fs + "/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})["count"]


def now():
    return datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def f13():
    d = os.path.join(R, "F13_Living_England"); out = os.path.join(d, "Living_England_Habitat_Map_Phase_4.gpkg")
    n = count(LE_FS)
    if not os.path.exists(out):
        j = jget(f"https://hub.arcgis.com/api/download/v1/items/{LE_ITEM}/geoPackage", {"redirect": "false", "layers": "0"})
        if j.get("status") != "Completed": sys.exit(f"F13 hub export not ready: {j}")
        download(j["resultUrl"], out, "F13", retries=50, timeout=300,
                 note="Living England Phase 4 GeoPackage, ArcGIS Hub export of NE item " + LE_ITEM + " (DSP zip capped at 1.09 GB)")
    got = pyogrio.read_info(out)
    print(f"F13 {os.path.basename(out)}: {got['features']:,} features (service {n:,}) | crs {got['crs']} | fields {list(got['fields'])}", flush=True)
    ok = got["features"] == n
    _log([now(), "F13", LE_FS, out, os.path.getsize(out), "", "VALID" if ok else "COUNT MISMATCH", f"features {got['features']} vs service {n}"])
    return ok


def f14():
    d = os.path.join(R, "F14_Priority_Habitat_Inventory"); out = os.path.join(d, "Priority_Habitats_Inventory_England.gpkg")
    lay = "priority_habitats_inventory_england"
    n = count(PHI_FS)
    hi = jget(PHI_FS + "/query", {"where": "1=1", "f": "json", "outStatistics": json.dumps(
        [{"statisticType": "max", "onStatisticField": "OBJECTID", "outStatisticFieldName": "m"}])})["features"][0]["attributes"]["m"]
    a = 1
    if os.path.exists(out):
        m = pyogrio.read_dataframe(out, sql=f"SELECT MAX(OBJECTID) AS m FROM {lay}", read_geometry=False)["m"][0]
        a = int(m) + 1 if m is not None else 1
        print(f"F14 resuming after OBJECTID {a - 1}", flush=True)
    page = 0
    while a <= hi:
        b = a + 1999
        j = jget(PHI_FS + "/query", {"where": f"OBJECTID BETWEEN {a} AND {b}", "outFields": "*", "orderByFields": "OBJECTID",
                                    "outSR": 27700, "f": "geojson"})
        if j["features"]:
            g = gpd.GeoDataFrame.from_features(j["features"], crs="EPSG:27700")
            pyogrio.write_dataframe(g, out, layer=lay, driver="GPKG", append=os.path.exists(out), promote_to_multi=True)
        a = b + 1; page += 1
        if page % 25 == 0: print(f"  F14 up to OBJECTID {b:,} / {hi:,}", flush=True)
    got = pyogrio.read_info(out, layer=lay)
    ver = pyogrio.read_dataframe(out, sql=f"SELECT Version, COUNT(*) AS n FROM {lay} GROUP BY Version", read_geometry=False)
    print(f"F14 {os.path.basename(out)}: {got['features']:,} features (service {n:,}) | crs {got['crs']} | versions {ver.values.tolist()}", flush=True)
    ok = got["features"] == n
    _log([now(), "F14", PHI_FS, out, os.path.getsize(out), "", "VALID" if ok else "COUNT MISMATCH",
          f"paged from NE FeatureServer; features {got['features']} vs service {n}; Version field {ver.values.tolist()}"])
    return ok


if __name__ == "__main__":
    want = sys.argv[1:] or ["F13", "F14"]
    res = {k: {"F13": f13, "F14": f14}[k]() for k in want}
    print("RESULT", res, flush=True)
    sys.exit(0 if all(res.values()) else 1)
