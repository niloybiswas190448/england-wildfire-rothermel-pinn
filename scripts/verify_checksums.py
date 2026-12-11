"""Verify large resumed downloads against publisher checksums (catches spliced or truncated resumes).
OS OpenData: MD5 from the OS Downloads API product listing. Geofabrik OSM: the .md5 file next to the dated snapshot.
Writes 00_docs/checksum_verification.csv."""
import os, glob, hashlib, csv, requests
R = r"D:\UCL_PHD\UK_Wildfire_Database"
UA = {"User-Agent": "academic-research-data-client/1.0"}

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

rows = []
os_targets = {"Terrain50": os.path.join(R, "04_terrain", "T4_OS_Terrain50")}
for p in ["OpenRoads", "OpenGreenspace", "OpenRivers", "BuiltUpAreas", "OpenMapLocal"]:
    os_targets[p] = os.path.join(R, "05_human_exposure", "H1_OS_open_data")
for prod, folder in os_targets.items():
    for d in requests.get(f"https://api.os.uk/downloads/v1/products/{prod}/downloads", headers=UA, timeout=60).json():
        path = os.path.join(folder, d["fileName"])
        if d.get("area") == "GB" and os.path.exists(path):
            got = md5(path); rows.append([prod, path, d.get("size"), os.path.getsize(path), d.get("md5"), got, got == d.get("md5")])

for path in glob.glob(os.path.join(R, "05_human_exposure", "H2_OpenStreetMap", "*.osm.pbf")):
    url = "https://download.geofabrik.de/europe/united-kingdom/" + os.path.basename(path) + ".md5"
    exp = requests.get(url, headers=UA, timeout=60).text.split()[0]
    got = md5(path); rows.append(["OSM", path, "", os.path.getsize(path), exp, got, got == exp])

out = os.path.join(R, "00_docs", "checksum_verification.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["product", "path", "expected_bytes", "bytes", "expected_md5", "md5", "match"]); w.writerows(rows)
for r in rows: print("OK  " if r[-1] else "BAD ", r[0], os.path.basename(r[1]), r[3])
print("wrote", out)
