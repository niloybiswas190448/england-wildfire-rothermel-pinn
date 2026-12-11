"""S1 SeasFire cube v0.5 (Hugging Face orion-ai-lab/seasfire_monthly, updated_cube; 2001-01-01..2025-12-27, 8-day, 0.25 deg, CC-BY-4.0).
Reads ONLY a Europe + Mediterranean window (lat 34-72 N, lon 12 W - 40 E) for every variable and writes a local Zarr (zstd).
Full cube (44 GB) does not fit on this machine; the window keeps the UK (target) and Mediterranean Europe (source regime)."""
import os, sys, time, datetime, xarray as xr, zarr
sys.path.insert(0, os.path.dirname(__file__)); from dl import _log
URL = "https://huggingface.co/datasets/orion-ai-lab/seasfire_monthly/resolve/main/updated_cube/seasfire_v0.5.zarr"
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\06_source_regimes\S1_SeasFire\seasfire_v0.5_Europe_34-72N_12W-40E.zarr"
ds = xr.open_zarr(URL, consolidated=True)
win = dict(latitude=slice(72, 34), longitude=slice(-12, 40))
done = set()
if os.path.exists(OUT):
    done = set(xr.open_zarr(OUT).data_vars)
for v in sorted(ds.data_vars):
    if v in done: continue
    for attempt in range(1, 7):  # transient HTTP truncation from the Hugging Face CDN; nothing is written until load() succeeds
        try:
            sub = ds[v].sel(**{k: s for k, s in win.items() if k in ds[v].dims}).load(); break
        except Exception as e:
            print(f"retry {attempt} {v}: {type(e).__name__}", flush=True); time.sleep(20 * attempt)
    else:
        print("FAILED", v, flush=True); continue
    out = sub.to_dataset(name=v)
    for k in out.variables: out[k].encoding = {}
    enc = {v: {"compressors": [zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")]}}
    out.to_zarr(OUT, mode="a", encoding=enc, consolidated=False, zarr_format=3)
    print("OK", v, dict(sub.sizes), flush=True)
zarr.consolidate_metadata(OUT)
size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
_log([datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "S1", URL, OUT, size, "", "OK", "Europe window subset, all variables"])
print("DONE seasfire", size / 1e9, "GB", flush=True)
