"""Extract selected members of a remote ZIP (HTTP range requests, zip64 + deflate/stored), without downloading the whole archive.
python remote_zip.py <url> <out_dir> [--include REGEX] [--exclude REGEX] [--list] [--id DATASET_ID]"""
import sys, os, re, struct, zlib, argparse, requests, time
sys.path.insert(0, os.path.dirname(__file__))
from dl import _log, sha256
import datetime
UA = {"User-Agent": "academic-research-data-client/1.0"}

def get(s, url, a, b, tries=6):
    for t in range(tries):
        try:
            r = s.get(url, headers={**UA, "Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code == 206: return r.content
            raise RuntimeError(r.status_code)
        except Exception as e:
            if t == tries - 1: raise
            time.sleep(5 * (t + 1))

def central_directory(s, url):
    size = int(s.head(url, headers=UA, allow_redirects=True).headers["Content-Length"])
    tail = get(s, url, max(0, size - 65536), size - 1)
    j = tail.rfind(b"PK\x06\x06"); i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<QQ", tail[j+40:j+56]) if j >= 0 else struct.unpack("<II", tail[i+12:i+20])
    cd = get(s, url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd) and cd[p:p+4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p+10:p+12])[0]
        csize, usize = struct.unpack("<II", cd[p+20:p+28])
        n, e, c = struct.unpack("<HHH", cd[p+28:p+34])
        off = struct.unpack("<I", cd[p+42:p+46])[0]
        flags = struct.unpack("<H", cd[p+8:p+10])[0]
        raw = cd[p+46:p+46+n]
        name = raw.decode("utf-8" if flags & 0x800 else "cp437", "replace")
        ex = cd[p+46+n:p+46+n+e]; q = 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q+4]); vals = ex[q+4:q+4+hl]; k = 0
            if hid == 1:
                if usize == 0xffffffff: usize = struct.unpack("<Q", vals[k:k+8])[0]; k += 8
                if csize == 0xffffffff: csize = struct.unpack("<Q", vals[k:k+8])[0]; k += 8
                if off == 0xffffffff: off = struct.unpack("<Q", vals[k:k+8])[0]; k += 8
            q += 4 + hl
        out.append(dict(name=name, method=method, csize=csize, usize=usize, off=off))
        p += 46 + n + e + c
    return size, out

def extract(s, url, m, dest, chunk=8 << 20):
    hdr = get(s, url, m["off"], m["off"] + 29)
    n, e = struct.unpack("<HH", hdr[26:30])
    start = m["off"] + 30 + n + e; end = start + m["csize"] - 1
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    d = zlib.decompressobj(-15) if m["method"] == 8 else None
    if m["method"] not in (0, 8): raise RuntimeError(f"unsupported method {m['method']}")
    with open(dest + ".part", "wb") as f:
        pos = start
        while pos <= end:
            b = get(s, url, pos, min(pos + chunk - 1, end)); pos += len(b)
            f.write(d.decompress(b) if d else b)
        if d: f.write(d.flush())
    os.replace(dest + ".part", dest)
    return os.path.getsize(dest)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("out")
    ap.add_argument("--include", default=".*"); ap.add_argument("--exclude", default="^$")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--id", default="")
    a = ap.parse_args()
    s = requests.Session()
    size, members = central_directory(s, a.url)
    sel = [m for m in members if not m["name"].endswith("/") and re.search(a.include, m["name"]) and not re.search(a.exclude, m["name"])]
    print(f"archive {size/1e9:.2f} GB, {len(members)} members, selected {len(sel)} = {sum(m['csize'] for m in sel)/1e6:.1f} MB compressed", flush=True)
    if a.list:
        for m in sel: print(f"{m['csize']/1e6:10.2f} MB  {m['name']}")
        sys.exit()
    for m in sel:
        dest = os.path.join(a.out, *m["name"].split("/"))
        if os.path.exists(dest) and os.path.getsize(dest) == m["usize"]: continue
        sz = extract(s, a.url, m, dest)
        ok = "OK" if sz == m["usize"] else f"SIZE_MISMATCH {sz}!={m['usize']}"
        _log([datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), a.id, a.url + "#" + m["name"], dest, sz, "", ok, "remote-zip member"])
        print(f"{ok} {sz/1e6:9.1f} MB {m['name']}", flush=True)
    print("DONE", flush=True)
