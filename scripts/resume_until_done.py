"""Persistent resumer for servers that drop long transfers (e.g. USGS edcintl).
Keeps resuming via HTTP Range while progress is being made, pins the file version with If-Range/ETag
(if the remote file changes, the server sends the whole new file and we restart cleanly), and only
finalises when the local size equals the server's total. Logs to download_log.csv via dl._log.
Usage: python resume_until_done.py <url> <dest> <dataset_id> [max_attempts]"""
import os, sys, time, datetime, requests
sys.path.insert(0, os.path.dirname(__file__))
from dl import _log, sha256, UA

url, dest, did = sys.argv[1], sys.argv[2], sys.argv[3]
max_attempts = int(sys.argv[4]) if len(sys.argv) > 4 else 300
part = dest + ".part"
os.makedirs(os.path.dirname(dest), exist_ok=True)
now = lambda: datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")

h = requests.head(url, headers=UA, allow_redirects=True, timeout=60)
total, etag = int(h.headers["Content-Length"]), h.headers.get("ETag")
print(f"remote size {total} bytes, etag {etag}", flush=True)
stalls = 0
for attempt in range(1, max_attempts + 1):
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have == total: break
    if have > total: os.remove(part); have = 0
    hdr = dict(UA)
    if have:
        hdr["Range"] = f"bytes={have}-"
        if etag: hdr["If-Range"] = etag
    try:
        with requests.get(url, headers=hdr, stream=True, timeout=120, allow_redirects=True) as r:
            if r.status_code == 200 and have:
                print("remote file changed or Range ignored: restarting from zero", flush=True)
                total = int(r.headers.get("Content-Length", total)); etag = r.headers.get("ETag", etag)
            elif r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            with open(part, "ab" if r.status_code == 206 else "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    except Exception as e:
        pass
    got = os.path.getsize(part) if os.path.exists(part) else 0
    stalls = stalls + 1 if got <= have else 0
    print(f"attempt {attempt}: {got/1e6:.1f}/{total/1e6:.1f} MB", flush=True)
    if stalls >= 10:
        break
    if got < total:
        time.sleep(min(60, 5 * (stalls + 1)))

size = os.path.getsize(part) if os.path.exists(part) else 0
if size == total:
    os.replace(part, dest)
    _log([now(), did, url, dest, size, sha256(dest), "OK", f"persistent resume, etag {etag}"])
    print(f"OK {size/1e6:9.1f} MB  {dest}", flush=True)
else:
    _log([now(), did, url, dest, size, "", "FAILED", f"incomplete after {attempt} attempts ({size}/{total})"])
    print(f"FAILED incomplete {size}/{total}", flush=True)
