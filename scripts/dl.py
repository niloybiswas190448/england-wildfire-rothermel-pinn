"""Shared resumable downloader with an append-only provenance log.
Usage as module: from dl import download; download(url, dest, dataset_id)"""
import os, sys, csv, time, hashlib, datetime, requests
ROOT = r"D:\UCL_PHD\UK_Wildfire_Database"
LOG = os.path.join(ROOT, "logs", "download_log.csv")
UA = {"User-Agent": "academic-research-data-client/1.0"}

def _log(row):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(["utc_time","dataset_id","url","path","bytes","sha256","status","note"])
        w.writerow(row)

def sha256(path, buf=1<<20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""): h.update(b)
    return h.hexdigest()

def download(url, dest, dataset_id="", retries=5, timeout=120, skip_existing=True, note="", hash_=True, session=None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    s = session or requests.Session()
    now = lambda: datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    if skip_existing and os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    part = dest + ".part"
    for attempt in range(1, retries+1):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            hdr = dict(UA); 
            if have: hdr["Range"] = f"bytes={have}-"
            with s.get(url, headers=hdr, stream=True, timeout=timeout, allow_redirects=True) as r:
                if r.status_code == 416:  # already complete
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk: f.write(chunk)
            break
        except Exception as e:
            if attempt == retries:
                _log([now(), dataset_id, url, dest, 0, "", "FAILED", f"{e}"])
                print(f"FAILED {url}: {e}", flush=True)
                return None
            time.sleep(5 * attempt)
    os.replace(part, dest)
    size = os.path.getsize(dest)
    _log([now(), dataset_id, url, dest, size, sha256(dest) if hash_ else "", "OK", note])
    print(f"OK {size/1e6:9.1f} MB  {dest}", flush=True)
    return dest

if __name__ == "__main__":
    download(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
