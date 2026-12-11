"""P6: input quality control + per-fire covariate table (paper section 2.6 "Data quality"; Tables S1-S2).

For every tier A/A+ event (training and hold-out) it
  QC   - counts missing values (NaN) per input layer: 8 domain bands, Living England fuel, 6 CFD wind-basis bands,
         ERA5-Land hourly forcing (missing hours inside the event window), HadUK-Grid antecedent weather;
       - checks physical ranges and flags outliers (thresholds in RANGE);
       - documents how each gap is filled in the model (FILL), so the paper can state it exactly;
  COV  - computes event descriptors over the burned envelope (union of VIIRS footprints): size and duration, terrain,
         fuel composition, peat, canopy, CFD wind heterogeneity, fire weather during the fire, 30-day antecedent
         rainfall and 7-day maximum temperature (HadUK-Grid 1 km).
Writes 08_spread_model/results/qc_inputs.csv, qc_summary.md, event_covariates.csv.
"""
import os, glob, warnings
import numpy as np, pandas as pd, rasterio, xarray as xr
from spread_common import Event, SM, ROOT, FUEL_SCHEMES, footprint_raster, fuel_raster

warnings.filterwarnings("ignore")
OUT = os.path.join(SM, "results"); os.makedirs(OUT, exist_ok=True)
HAD = os.path.join(ROOT, r"02_weather_climate\W3_HadUK_Grid\1km\day")
RANGE = {"dem_m": (-5, 1000), "slope_deg": (0, 60), "canopy_h_m": (0, 45), "peat_depth": (0, 1000),
         "ws10_ms": (0, 25), "t2m_c": (-15, 38), "rh_pct": (5, 100), "emc_pct": (2, 35), "speedup": (0.2, 3.0)}
FILL = {"dem_m": "NaN -> domain mean before gradients (sea/estuary cells only)",
        "wind basis": "NaN (solid terrain cells) -> identity (ERA5 wind unchanged)",
        "fuel": "Living England 'Unclassified' / gaps -> WorldCover+NFI class; non-burnable = 0",
        "forcing": "hourly series linearly interpolated in time; rows with NaN dropped",
        "canopy_h_m": "descriptor only (not a model input); NaN ignored", "peat_depth": "NaN = outside mapped peat -> 0 (not missing)"}
LE = FUEL_SCHEMES["le"]["names"]


def haduk(var, t0, cx, cy, days):
    """Daily HadUK-Grid series at the 1 km cell containing (cx, cy) for the `days` days before t0 (inclusive of t0-1)."""
    days_ = pd.date_range(t0.normalize() - pd.Timedelta(days=days), t0.normalize() - pd.Timedelta(days=1))
    ser = {}
    for ym in sorted({d.strftime("%Y%m") for d in days_}):                # one file open per month, not per day
        f = glob.glob(os.path.join(HAD, var, f"{var}_hadukgrid_uk_1km_day_{ym}01-*.nc"))
        if not f: continue
        with xr.open_dataset(f[0], engine="netcdf4") as ds:
            v = ds[var].sel(projection_x_coordinate=cx, projection_y_coordinate=cy, method="nearest").load()
            for t, x in zip(pd.to_datetime(v.time.values), v.values): ser[t.normalize()] = float(x)
    return np.array([ser.get(d, np.nan) for d in days_])


def one(eid):
    e = Event(eid); m = e.meta
    with rasterio.open(os.path.join(SM, "domains", f"event_{eid}.tif")) as s: st = s.read(); names = s.descriptions
    with rasterio.open(os.path.join(SM, "wind", f"event_{eid}_wind_basis.tif")) as s: wb = s.read(); wn = s.descriptions
    L = dict(zip(names, st)); W = dict(zip(wn, wb)); fuel = fuel_raster(eid)
    env = np.isfinite(footprint_raster(e, e.det))                         # burned envelope (VIIRS footprint union)
    q = {"event_id": eid, "tier": m.tier, "zone": m.zone, "holdout": bool(m.holdout), "n_cells": st[0].size}
    for k in names: q[f"null_{k}"] = float(np.isnan(L[k]).mean())
    for k in wn: q[f"null_wind_{k}"] = float(np.isnan(W[k]).mean())
    q["null_fuel_le"] = float((fuel == 255).mean()); q["nonburnable_domain"] = float((fuel == 0).mean())
    q["nonburnable_envelope"] = float((fuel[env] == 0).mean()) if env.any() else np.nan
    # forcing completeness inside [t0-48 h, t_end+24 h]
    f = e.forcing                                                          # hours the model integrates over: [t0 - 6 h, t0 + t_end]
    want = pd.date_range((e.t0 - pd.Timedelta(hours=6)).ceil("h"), (e.t0 + pd.Timedelta(hours=e.t_end)).floor("h"), freq="h")
    q["forcing_hours_expected"] = len(want); q["forcing_hours_missing"] = int(len(want.difference(pd.DatetimeIndex(f.time))))
    q["forcing_cell_offset_km"] = getattr(e, "forcing_offset_km", np.nan)
    ws = np.hypot(f.u10, f.v10)
    sp = np.hypot(W["Se_u"], W["Se_v"])
    for k, x in [("dem_m", L["dem_m"]), ("slope_deg", L["slope_deg"]), ("canopy_h_m", L["canopy_h_m"]), ("peat_depth", L["peat_depth"]),
                 ("ws10_ms", ws), ("t2m_c", f.t2m), ("rh_pct", f.rh), ("emc_pct", f.m), ("speedup", sp)]:
        x = np.asarray(x, float); x = x[np.isfinite(x)]; lo, hi = RANGE[k]
        q[f"min_{k}"] = float(x.min()) if len(x) else np.nan; q[f"max_{k}"] = float(x.max()) if len(x) else np.nan
        q[f"out_of_range_{k}"] = float(((x < lo) | (x > hi)).mean()) if len(x) else np.nan
    hb = np.isin(fuel, (3, 4)) & np.isfinite(L["canopy_h_m"])               # heather + bog: true canopy ~0-1 m
    q["canopy_median_heath_bog_m"] = float(np.median(L["canopy_h_m"][hb])) if hb.any() else np.nan
    q["canopy_share_gt3m_heath_bog"] = float((L["canopy_h_m"][hb] > 3).mean()) if hb.any() else np.nan
    q["n_det"] = len(e.det); q["dup_det"] = int(e.det.duplicated(["x", "y", "t_h"]).sum())
    q["perimeter"] = e.perimeter is not None

    # ---- covariates (descriptors of the fire, over the burned envelope)
    burn = (f.t_h >= 0) & (f.t_h <= e.t_end - 12)
    fb = f[burn] if burn.sum() >= 2 else f[(f.t_h >= -6) & (f.t_h <= 24)]
    u, v = fb.u10.values, fb.v10.values; wsb = np.hypot(u, v)
    dem = L["dem_m"][env]; slope = L["slope_deg"][env]
    c = {"event_id": eid, "tier": m.tier, "zone": m.zone, "holdout": bool(m.holdout), "year": e.t0.year, "month": e.t0.month,
         "doy": e.t0.dayofyear, "duration_h": float(e.overpass_times.max()), "n_overpasses": len(e.overpass_times),
         "n_detections": len(e.det), "envelope_ha": float(env.sum() * 0.09),
         "elev_mean_m": float(np.nanmean(dem)), "relief_m": float(np.nanpercentile(dem, 95) - np.nanpercentile(dem, 5)),
         "slope_mean_deg": float(np.nanmean(slope)), "slope_p90_deg": float(np.nanpercentile(slope, 90)),
         "canopy_mean_m": float(np.nanmean(L["canopy_h_m"][env])),
         "peat_share": float(np.nanmean(np.nan_to_num(L["peat_depth"][env]) >= 30)),
         "cfd_speedup_mean": float(np.nanmean(sp[env])), "cfd_speedup_cv": float(np.nanstd(sp[env]) / np.nanmean(sp[env])),
         "ws_mean_ms": float(wsb.mean()), "ws_max_ms": float(wsb.max()),
         "wind_steadiness": float(np.hypot(u.mean(), v.mean()) / max(wsb.mean(), 1e-6)),     # 1 = constant direction
         "t2m_mean_c": float(fb.t2m.mean()), "rh_min_pct": float(fb.rh.min()), "emc_mean_pct": float(fb.m.mean()),
         "emc_min_pct": float(fb.m.min())}
    fe = fuel[env]
    for k, nm in LE.items():
        c["share_" + nm.split(" (")[0].replace(" ", "_").replace("/", "_")] = float((fe == k).mean()) if len(fe) else np.nan
    c["share_woodland"] = c.pop("share_broadleaf_mixed_wood") + c.pop("share_conifer_wood")
    rain = haduk("rainfall", e.t0, e.cx, e.cy, 30); tmax = haduk("tasmax", e.t0, e.cx, e.cy, 7)
    c["rain_30d_mm"] = float(np.nansum(rain)) if np.isfinite(rain).sum() >= 25 else np.nan
    c["dry_days_30d"] = float((rain < 1).sum()) if np.isfinite(rain).sum() >= 25 else np.nan
    c["tasmax_7d_c"] = float(np.nanmean(tmax)) if np.isfinite(tmax).sum() >= 5 else np.nan
    q["null_haduk_rain_days"] = int(np.isnan(rain).sum()); q["null_haduk_tmax_days"] = int(np.isnan(tmax).sum())
    return q, c


if __name__ == "__main__":
    ev = pd.read_csv(os.path.join(SM, "events", "events_spread.csv"))
    ev = ev[ev.tier != "B"]
    Q, C = [], []
    for eid in ev.event_id:
        try:
            q, c = one(int(eid)); Q.append(q); C.append(c); print(eid, "ok", flush=True)
        except Exception as ex:
            Q.append({"event_id": int(eid), "error": f"{type(ex).__name__}: {str(ex)[:150]}"}); print(eid, "ERROR", ex, flush=True)
    Q, C = pd.DataFrame(Q), pd.DataFrame(C)
    Q.to_csv(os.path.join(OUT, "qc_inputs.csv"), index=False); C.to_csv(os.path.join(OUT, "event_covariates.csv"), index=False)

    # ---- summary
    L = ["# Input data quality (tier A/A+ fires)", "", f"Fires checked: {len(Q)}; failed to load: {int(Q.get('error', pd.Series(dtype=str)).notna().sum())}", "",
         "## Missing values (share of cells / hours; mean and worst fire)", "", "| Input | Mean missing | Worst fire | How the model handles it |", "|---|---|---|---|"]
    for col in [c for c in Q if c.startswith("null_")]:
        key = col[5:]; fill = next((v for k, v in FILL.items() if key.startswith(k.split(" ")[0]) or (k == "wind basis" and "wind" in key)), "")
        L.append(f"| {key} | {Q[col].mean():.2%} | {Q[col].max():.2%} | {fill} |" if "haduk" not in key else
                 f"| {key} (days of 30/7) | {Q[col].mean():.2f} | {Q[col].max():.0f} | covariate set to NaN if > 5 days missing |")
    L.append(f"| ERA5-Land forcing hours | {Q.forcing_hours_missing.sum()} missing of {Q.forcing_hours_expected.sum()} | {Q.forcing_hours_missing.max()} | {FILL['forcing']} |")
    L += ["", "## Physical range checks (share of values outside the plausible range)", "", "| Variable | Range | Fires with any | Worst share | Observed min-max |", "|---|---|---|---|---|"]
    for k, (lo, hi) in RANGE.items():
        o = Q[f"out_of_range_{k}"]
        L.append(f"| {k} | {lo} to {hi} | {(o > 0).sum()} | {o.max():.2%} | {Q[f'min_{k}'].min():.1f} to {Q[f'max_{k}'].max():.1f} |")
    L += ["", f"ERA5-Land forcing cell (nearest land cell) to fire centre: median {Q.forcing_cell_offset_km.median():.1f} km, "
          f"max {Q.forcing_cell_offset_km.max():.1f} km (ERA5-Land grid ≈ 9 km; coastal fires use the nearest land cell).",
          f"HadUK-Grid ends in 2025: antecedent rain/temperature are NaN for the {int(C.rain_30d_mm.isna().sum())} fires without full coverage.",
          f"DEM below -5 m: {int((Q.out_of_range_dem_m > 0).sum())} fires, ≤ {Q.out_of_range_dem_m.max():.2%} of cells (pits/estuary artefacts; negligible). "
          f"CFD speed-up < 0.2 or > 3: ≤ {Q.out_of_range_speedup.max():.2%} of cells (sheltered lee cells next to terrain).",
          "", f"Duplicate detections: {int(Q.dup_det.sum())}. Fires with a mapped perimeter: {int(Q.perimeter.sum())}.",
          f"Canopy height (ETH 2020) on heather/bog cells: median of fire medians {Q.canopy_median_heath_bog_m.median():.1f} m; "
          f"share > 3 m: median {Q.canopy_share_gt3m_heath_bog.median():.0%} -> canopy height is unreliable on moorland and is not used.",
          f"Non-burnable share inside the burned envelope: median {Q.nonburnable_envelope.median():.1%}, max {Q.nonburnable_envelope.max():.1%}.",
          "", "## Covariate completeness", "", "| Covariate | Missing fires |", "|---|---|"]
    for col in C.columns[4:]:
        L.append(f"| {col} | {int(C[col].isna().sum())} |")
    open(os.path.join(OUT, "qc_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
