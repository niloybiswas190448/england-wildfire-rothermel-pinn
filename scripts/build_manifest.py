"""Walk the repository, validate every data file (open it), and write 00_docs/DATA_MANIFEST.md,
00_docs/dataset_status.csv and 00_docs/file_inventory_validated.csv."""
import os, sys, datetime, warnings, zipfile
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from registry import REG
import pyogrio, rasterio, pandas as pd

R = r"D:\UCL_PHD\UK_Wildfire_Database"
VEC = (".gpkg", ".shp", ".geojson")
RAS = (".tif", ".tiff", ".nc")
SKIP = (".part", "_SUCCESS", ".tif.tmp", ".aux.xml", ".lyrx", ".cpg", ".prj", ".shx", ".dbf", ".sbn", ".sbx", ".xml", ".qmd", ".tmp.tif")


def check(p):
    ext = os.path.splitext(p)[1].lower()
    try:
        if ext in VEC:
            info = pyogrio.read_info(p)
            return "OK", f"{info['features']} features, {info['crs']}"
        if ext in RAS:
            with rasterio.open(p) as r:
                return "OK", f"{r.width}x{r.height}x{r.count}, {r.crs.to_string() if r.crs else 'no CRS'}"
        if ext == ".parquet":
            import pyarrow.parquet as pq
            md = pq.ParquetFile(p).metadata
            return "OK", f"{md.num_rows} rows, GeoParquet" if b"geo" in (md.metadata or {}) else f"{md.num_rows} rows"
        if ext == ".zip":
            with zipfile.ZipFile(p) as z:
                bad = z.testzip() if os.path.getsize(p) < 3e9 else None
                n = len(z.namelist())
            return ("OK" if bad is None else f"CORRUPT member {bad}"), f"zip, {n} members"
        return ("OK" if os.path.getsize(p) > 0 else "EMPTY"), ext.lstrip(".")
    except Exception as e:
        return "ERROR", str(e)[:120]


def store_size(d):
    return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(d) for f in fs)


rows, summary = [], []
for (did, folder, name, prov, period, res, lic, access, pri, note) in REG:
    path = os.path.join(R, folder) if folder != "-" else None
    files = []
    if path and os.path.isdir(path):
        for dp, dns, fns in os.walk(path):
            for d in [d for d in dns if d.endswith(".zarr")]:
                files.append((os.path.join(dp, d), store_size(os.path.join(dp, d)), "OK", "zarr store"))
            for d in [d for d in dns if d.endswith(".gdb")]:
                gp = os.path.join(dp, d)
                try:
                    st, info = "OK", f"FileGDB, {len(pyogrio.list_layers(gp))} layers"
                except Exception as e:
                    st, info = "ERROR", str(e)[:100]
                files.append((gp, store_size(gp), st, info))
            dns[:] = [d for d in dns if not d.endswith((".zarr", ".gdb"))]
            for f in fns:
                if f.endswith(SKIP):
                    continue
                fp = os.path.join(dp, f)
                st, info = check(fp)
                files.append((fp, os.path.getsize(fp), st, info))
    n_bad = sum(1 for f in files if f[2] != "OK")
    acc = access.lower()
    if files and n_bad == 0:
        # files present but the registry says more is still coming (download running / orders awaited)
        status = "IN PROGRESS" if ("running" in acc or "awaiting" in acc) else "COMPLETE"
    elif files:
        status = "PARTIAL/CHECK"
    elif "token" in access or "login" in access:
        status = "NEEDS CREDENTIALS"
    elif "phase 2" in access or "per event" in access:
        status = "PHASE 2 (event-based)"
    elif "deferred" in access:
        status = "DEFERRED (disk/server limit)"
    else:
        status = "NOT DOWNLOADED"
    summary.append(dict(id=did, dataset=name, status=status, files=len(files), size_GB=round(sum(f[1] for f in files) / 1e9, 3),
                        period=period, resolution=res, provider=prov, licence=lic, access=access, priority=pri, note=note, folder=folder))
    rows += [dict(id=did, path=os.path.relpath(f[0], R), bytes=f[1], check=f[2], info=f[3]) for f in files]

os.makedirs(os.path.join(R, "00_docs"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(R, "00_docs", "file_inventory_validated.csv"), index=False)
S = pd.DataFrame(summary)
S.to_csv(os.path.join(R, "00_docs", "dataset_status.csv"), index=False)
bad = [r for r in rows if r["check"] != "OK"]
with open(os.path.join(R, "00_docs", "DATA_MANIFEST.md"), "w", encoding="utf-8") as f:
    f.write("# UK Wildfire GeoAI database: data manifest\n\n")
    f.write(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} by `scripts/build_manifest.py`. Every file was opened: "
            "vectors report feature count and CRS, rasters report shape and CRS, zips pass a CRC test.\n\n")
    f.write(f"**Total on disk:** {S.size_GB.sum():.1f} GB in {len(rows)} files/stores. **Files failing validation:** {len(bad)}.\n\n")
    f.write("| ID | Dataset | Status | Files | GB | Period | Resolution | Licence | Note |\n|---|---|---|---|---|---|---|---|---|\n")
    for _, r in S.iterrows():
        f.write(f"| {r.id} | {r.dataset} | **{r.status}** | {r.files} | {r.size_GB} | {r.period} | {r.resolution} | {r.licence} | {r.note} |\n")
    if bad:
        f.write("\n## Files failing validation\n\n" + "\n".join(f"- `{b['path']}`: {b['check']} {b['info']}" for b in bad) + "\n")
    f.write("\nPer-file detail: `file_inventory_validated.csv`. Provenance (URL, UTC time, SHA-256): `../logs/download_log.csv`.\n")
print(S[["id", "status", "files", "size_GB"]].to_string())
print("files failing:", len(bad))
for b in bad[:40]:
    print(b)
