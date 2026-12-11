"""M4 baseline 2/3 (MANUSCRIPT_PLAN section 6): minimum-travel-time (MTT) fire spread, the FlamMap algorithm (Finney 2002).

Time-dependent Dijkstra on the 30 m grid with a 16-neighbour stencil. Edge a->b travel time = d/2 * (1/R_a + 1/R_b),
R from the same law as the PINN, evaluated at the arrival time of a (hourly CFD wind and Simard moisture):
    R = r_fuel * exp(-k (m - 10)) * exp(a_w W.n + a_s grad z.n)
Parameters: "literature" = the PINN prior means (r 0.05 km/h, a_w 0.25, a_s 3.9, k 0.108)  -> physics-only baseline
            or a JSON of fitted parameters (e.g. from the PINN or from plain calibration)   -> calibrated physics
Ignition: cells under the first-overpass VIIRS footprints at t = their detection time. No other detections are used.
Evaluation: identical to m3 (held-out overpasses = every 4th after the first; bracket violation, position error, Sorensen).
Usage: python m4_mtt_baseline.py <event_id> [params.json]
"""
import os, sys, json, heapq, time
import numpy as np, pandas as pd, rasterio
from scipy.ndimage import distance_transform_edt
from shapely import contains_xy
from spread_common import Event, SM, FUEL_NAMES, NFUEL, RUN_DIR, SCHEME, SUFFIX, CURING, FUEL_SCHEMES, evaluate as evaluate_shared, split

OUT = os.path.join(SM, "baselines" + SUFFIX); os.makedirs(OUT, exist_ok=True)
NB = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0) and np.gcd(abs(di), abs(dj)) == 1]   # 16 neighbours
LIT = {"r_kmh": {FUEL_NAMES[i]: 0.05 for i in range(1, NFUEL)}, "a_w_per_ms": 0.25, "a_s": 3.9, "k_per_pct": 0.108}


LIVE_HERB = {1: 30, 2: 30, 3: 30, 4: 30, 5: 60, 6: 90, 7: 90, 8: 90, 9: 60, 10: 60, 11: 60, 12: 30}   # % by month (curing schedule)


def rothermel_tables(month):
    """Per UK fuel class: R0(m1) table on 1-40 % and the wind/slope constants (Scott & Burgan model via UK2FM)."""
    import rothermel as ro
    mg = np.arange(1, 40.01, 0.25); tab = {}
    for k, fm in FUEL_SCHEMES[SCHEME]["fm"].items():
        R0, c = ro.no_wind_no_slope(fm, mg, live_herb=30.0 if CURING == "cured" else LIVE_HERB[month], live_woody=90.0)
        tab[k] = (R0, c["C"], c["B"], c["E"], c["ratio"], c["beta"], FUEL_SCHEMES[SCHEME]["waf"][k])
    return mg, tab


def mtt(ev, P, t_max, seeds=None, physics="loglinear"):
    L = ev.layers; ny, nx = ev.shape
    if physics == "loglinear":
        logr = np.full(NFUEL, np.log(1e-3))
        for i in range(1, NFUEL): logr[i] = np.log(P["r_kmh"][FUEL_NAMES[i]])
        base = logr[L["fuel"]]
    else:
        mg, tab = rothermel_tables(int(ev.t0.month))
        # calibrated Rothermel (PINN adjustment factors) if P carries them; standard Scott & Burgan otherwise
        adj = {k: (P.get("adj", {}).get(FUEL_NAMES[k], 1.0) if P else 1.0) for k in range(1, NFUEL)}
        cw, cs = (P.get("c_w", 1.0), P.get("c_s", 1.0)) if P else (1.0, 1.0)
    f = ev.forcing; th = f.t_h.values
    T = np.full((ny, nx), np.inf); done = np.zeros((ny, nx), bool); h = []
    d = ev.det; first = d[~np.isfinite(d.t_prev)] if seeds is None else seeds
    for r in first.itertuples():                                                     # ignition footprints
        i0 = int((r.xk * 1000 + ev.cx - r.scan * 500 - ev.x0) // 30); i1 = int((r.xk * 1000 + ev.cx + r.scan * 500 - ev.x0) // 30)
        j0 = int((ev.y1 - (r.yk * 1000 + ev.cy + r.track * 500)) // 30); j1 = int((ev.y1 - (r.yk * 1000 + ev.cy - r.track * 500)) // 30)
        for j in range(max(j0, 0), min(j1, ny - 1) + 1):
            for i in range(max(i0, 0), min(i1, nx - 1) + 1):
                if r.t_h < T[j, i]: T[j, i] = r.t_h; heapq.heappush(h, (r.t_h, j, i))
    dirs = np.array([(dj * 0.03, -di * 0.03) for di, dj in NB])                      # (dx east km, dy north km); di = row offset
    dist = np.hypot(dirs[:, 0], dirs[:, 1]); nvec = dirs / dist[:, None]
    while h:
        t, j, i = heapq.heappop(h)
        if done[j, i] or t > t_max: continue
        done[j, i] = True
        ue, vn, m = np.interp(t, th, f.u10.values), np.interp(t, th, f.v10.values), np.interp(t, th, f.m.values)
        jj = j + np.array([di for di, dj in NB]); ii = i + np.array([dj for di, dj in NB])
        ok = (jj >= 0) & (jj < ny) & (ii >= 0) & (ii < nx)
        jj, ii, nv, dd = jj[ok], ii[ok], nvec[ok], dist[ok]

        def R(a, b):
            W = (ue * L["Se_u"][a, b] + vn * L["Sn_u"][a, b]) * nv[:, 0] + (ue * L["Se_v"][a, b] + vn * L["Sn_v"][a, b]) * nv[:, 1]
            S = L["dzdx"][a, b] * nv[:, 0] + L["dzdy"][a, b] * nv[:, 1]
            if physics == "loglinear":
                return np.exp(base[a, b] - P["k_per_pct"] * (m - 10) + P["a_w_per_ms"] * W + P["a_s"] * S)
            out = np.full(W.shape, 1e-3)                                       # non-burnable: 1 m/h
            fu = L["fuel"][a, b]
            for k in np.unique(fu):
                if k == 0: continue
                R0t, C, B, E, ratio, beta, waf = tab[int(k)]; sel = fu == k
                R0 = np.interp(m, mg, R0t) * adj[int(k)]
                U = np.maximum(W[sel], 0) * 0.87 * waf * 196.85
                out[sel] = np.maximum(R0 * (1 + cw * C * U ** B * ratio ** -E + cs * 5.275 * beta ** -0.3 * np.maximum(S[sel], 0) ** 2) * 0.018288, 1e-3)
            return out
        tt = t + dd / 2 * (1 / R(np.full_like(jj, j), np.full_like(ii, i)) + 1 / R(jj, ii))
        for a, b, v in zip(jj, ii, tt):
            if not done[a, b] and v < T[a, b]:
                T[a, b] = v; heapq.heappush(h, (v, a, b))
    return T


def evaluate(ev, T, tag):
    d = ev.det; test_t = ev.overpass_times[1:][3::4]; te = d[d.t_h.isin(test_t)]
    viol, pos = [], []
    for r in te.itertuples():
        j = int(np.clip((ev.y1 - (r.yk * 1000 + ev.cy)) // 30, 0, T.shape[0] - 1)); i = int(np.clip((r.xk * 1000 + ev.cx - ev.x0) // 30, 0, T.shape[1] - 1))
        hw, hh = max(int(r.scan * 500 // 30), 1), max(int(r.track * 500 // 30), 1)
        smin = np.min(T[max(j - hh, 0):j + hh + 1, max(i - hw, 0):i + hw + 1])
        v = max(0, smin - r.t_h) + (max(0, r.t_prev - smin) if (r.is_new and np.isfinite(r.t_prev)) else 0)
        viol.append(min(v, 1e3))
        burned = T <= r.t_h
        pos.append(distance_transform_edt(~burned)[j, i] * 0.03 if burned.any() else np.nan)
    GX, GY = ev.grid_km(); Xm, Ym = GX * 1000 + ev.cx, GY * 1000 + ev.cy
    sor = np.nan
    if ev.perimeter is not None:
        A = contains_xy(ev.perimeter, Xm, Ym); Bm = T <= ev.t_end
        sor = 2 * (A & Bm).sum() / max(A.sum() + Bm.sum(), 1)
    return {"event_id": ev.eid, "model": tag, "n_test_det": len(te), "test_bracket_violation_h": float(np.mean(viol)) if viol else np.nan,
            "test_position_error_km": float(np.nanmean(pos)) if pos else np.nan, "final_sorensen": float(sor),
            "burned_area_ha": float(np.isfinite(T).sum() * 0.09 if False else (T <= ev.t_end).sum() * 0.09)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("eid", type=int); ap.add_argument("--params")
    ap.add_argument("--task", default="recon", choices=["recon", "forecast"]); ap.add_argument("--tc", type=float, default=24.0)
    ap.add_argument("--physics", default="loglinear", choices=["loglinear", "rothermel"])
    a = ap.parse_args(); eid = a.eid; ev = Event(eid)
    P, tag = (json.load(open(a.params)), "mtt_calibrated") if a.params else (LIT, "mtt_literature")
    if a.physics == "rothermel": tag = "mtt_rothermel_calibrated" if a.params else "mtt_rothermel_SB"
    if a.physics == "rothermel" and not a.params: P = None
    tr, te = split(ev, a.task, a.tc)
    seeds = None if a.task == "recon" else tr      # recon: from first-overpass footprints; forecast: from all footprints up to tc
    t0 = time.time(); T = mtt(ev, P, (ev.t_end if a.task == "recon" else a.tc + 48) + 24, seeds, a.physics)
    m = {"event_id": eid, "model": tag, **evaluate_shared(ev, T, te, a.task), "fit_seconds": round(time.time() - t0)}
    prof = dict(driver="GTiff", height=T.shape[0], width=T.shape[1], count=1, dtype="float32", crs="EPSG:27700", transform=ev.tr, compress="deflate", nodata=np.inf)
    with rasterio.open(os.path.join(OUT, f"event_{eid}_{a.task}_{tag}_arrival_h.tif"), "w", **prof) as o: o.write(T.astype(np.float32), 1)
    m["fuel_scheme"] = SCHEME; f = os.path.join(RUN_DIR, "metrics.jsonl")
    open(f, "a").write(json.dumps(m) + chr(10))
    print(json.dumps(m, indent=1))
