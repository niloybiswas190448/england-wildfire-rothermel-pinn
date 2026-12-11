"""Natural England habitat maps for England (open, OGL) - fine fuel-type detail that WorldCover lacks.

F13  Living England Habitat Map, Phase 4 (published 2025-11-18): satellite-based habitat probability map,
     incl. bracken, dwarf shrub heath, bog, acid/calcareous grassland, conifer vs broadleaf woodland.
F14  Priority Habitats Inventory (England), national single layer (record modified 2026-11-26):
     mapped extent of priority habitats (blanket bog, upland/lowland heathland, purple moor grass ...).

Both come as GeoPackage zips from the Defra Data Services Platform (environment.data.gov.uk), with a
Content-Length, so a cut-off transfer is detected; the server ignores Range, so a retry restarts.
After download: unzip, open every layer (feature count, CRS), log, delete the zip only if all layers open.
Usage: python get_ne_habitats.py
"""
import os, sys, zipfile, datetime
from urllib.parse import quote
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl import download, _log

R = r"D:\UCL_PHD\UK_Wildfire_Database\03_fuel_vegetation_soil"
API = "https://environment.data.gov.uk/api/file/download?fileDataSetId={}&fileName={}"
SETS = {
    "F13": ("F13_Living_England", "1e6bc6dd-ee15-4bf4-b913-9ccfdf557646", "Living_England_Habitat_Map_Phase_4.gpkg.zip",
            ["Edition 1 NERR108 Living England Satellite based habitat classification- Technical User Guide.pdf",
             "Living England Habitat Map Phase 4 Attribute Metadata.pdf",
             "Living England Habitat Map Phase 4 Spatial Metadata.pdf"]),
    "F14": ("F14_Priority_Habitat_Inventory", "d30e3fa2-5ca6-4851-b19d-1429ad9d84e0", "Priority_Habitats_Inventory_England.gpkg.zip",
            ["PHI V3 Datasets.xlsx", "Priority_Habitats_Inventory_Attribute_Metadata.pdf",
             "Priority_Habitats_Inventory_Spatial_Metadata.pdf"]),
}
now = lambda: datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def main():
    import pyogrio
    for did, (folder, fid, zname, docs) in SETS.items():
        d = os.path.join(R, folder)
        for doc in docs:
            download(API.format(fid, quote(doc)), os.path.join(d, "docs", doc), did, note="documentation")
        if any(f.endswith(".gpkg") for f in os.listdir(d)):
            print(did, "gpkg already present", flush=True)
            continue
        z = download(API.format(fid, quote(zname)), os.path.join(d, zname), did, retries=6, timeout=300,
                     note="OGL; Natural England copyright, OS crown copyright where applicable")
        if not z:
            continue
        with zipfile.ZipFile(z) as zf:
            members = zf.namelist()
            zf.extractall(d)
        ok = True
        for g in [m for m in members if m.lower().endswith(".gpkg")]:
            p = os.path.join(d, g)
            try:
                for name, gtype in pyogrio.list_layers(p):
                    info = pyogrio.read_info(p, layer=name)
                    msg = f"layer {name} ({gtype}): {info['features']:,} features, CRS {info['crs']}, fields {list(info['fields'])[:12]}"
                    print(did, g, msg, flush=True)
                    _log([now(), did, z, p, os.path.getsize(p), "", "OK", "unzipped; " + msg[:300]])
            except Exception as e:
                ok = False
                print(did, "CHECK FAILED", g, e, flush=True)
        if ok and any(m.lower().endswith(".gpkg") for m in members):
            sz = os.path.getsize(z); os.remove(z)
            _log([now(), did, z, z, sz, "", "DELETED", "zip deleted after GeoPackage opened and was logged"])
            print(did, "zip deleted after check", flush=True)


if __name__ == "__main__":
    main()
