"""H2 OpenStreetMap UK extract (Geofabrik), pinned to a dated snapshot.

Geofabrik's "-latest" URL is a 307 redirect to a dated file (e.g. united-kingdom-261207.osm.pbf) that is replaced daily.
A resumed (HTTP Range) download of "-latest" that spans the daily update would splice two different files together,
so we resolve the dated name once, download that exact file, and verify it against Geofabrik's published MD5.
Single connection only (Geofabrik asks users not to use parallel download accelerators). Licence: ODbL 1.0."""
import sys, os, hashlib, requests
sys.path.insert(0, os.path.dirname(__file__))
from dl import download, UA

BASE = "https://download.geofabrik.de/europe/united-kingdom/"
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\05_human_exposure\H2_OpenStreetMap"

r = requests.head(BASE + "united-kingdom-latest.osm.pbf", headers=UA, allow_redirects=False, timeout=60)
dated = r.headers["Location"].rsplit("/", 1)[-1] if r.status_code in (301, 302, 303, 307, 308) else "united-kingdom-latest.osm.pbf"
dest = os.path.join(OUT, dated)
print("pinned snapshot:", dated, flush=True)

# A partial file from the earlier unpinned run holds bytes of the 2026-12-07 snapshot; reuse it only if it matches.
old_part = os.path.join(OUT, "united-kingdom-latest.osm.pbf.part")
if os.path.exists(old_part):
    if dated == "united-kingdom-261207.osm.pbf" and not os.path.exists(dest + ".part"):
        os.replace(old_part, dest + ".part"); print("resuming from earlier partial file", flush=True)
    else:
        os.remove(old_part); print("discarded partial file from a different snapshot", flush=True)

expected = requests.get(BASE + dated + ".md5", headers=UA, timeout=60).text.split()[0]
if download(BASE + dated, dest, "H2", retries=30, timeout=600, note=f"Geofabrik snapshot {dated}; md5 {expected}"):
    h = hashlib.md5()
    with open(dest, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    if h.hexdigest() == expected:
        print("MD5 OK", expected, flush=True)
    else:
        os.replace(dest, dest + ".corrupt")
        print("MD5 MISMATCH: got", h.hexdigest(), "expected", expected, "-> renamed to .corrupt", flush=True)
print("DONE osm", flush=True)
