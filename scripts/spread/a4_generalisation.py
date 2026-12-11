"""A4: generalisation (spatial / environmental cross-validation), sensitivity and parameter uncertainty of the
PINN-calibrated Rothermel forecast. Unit of independence = the fire event (pixels within a fire are never split).

  cv     Forecast each training fire (seeded with detections <= 24 h, scored on 24-72 h) with spread parameters pooled
         (m5.pool: burned-area-weighted) from a strategy-specific set of OTHER training fires:
           insample      all training fires INCLUDING the target            (optimistic reference; leaks the target)
           lofo          all other training fires                           (= m5 leave-one-fire-out)
           buffer25/50/100  other fires farther than 25/50/100 km from the target (spatially buffered LOFO)
           lozo          only fires of the OTHER zone (upland <-> lowland)  (environmental extrapolation)
           block5        leave-one-spatial-block-out, k-means (k = 5) on fire centroids
         --final adds 'temporal': pool all training fires (2012-24), forecast the 2025-26 hold-out. Run ONCE, at the end.
  sens   Representative fires (rule below): one-at-a-time (OAT) sweeps and Morris elementary effects (SALib, r = 10) for
         ln adj(dominant fuel), ln c_w, ln c_s, wind-speed scale, wind-direction offset, fuel-moisture offset; outputs
         burned_sorensen (skill) and ln burned area at t_end; per-cell burn frequency across the Morris runs
         (spatial sensitivity).
  unc    Representative fires: B = 40 bootstrap pooling sets (training fires other than the target, resampled with
         replacement) -> ensemble of arrival maps -> burn probability at t_end; skill distribution.
  sobol  Variance-based (Sobol, Saltelli sampling, N = 2048) sensitivity of the POINT Rothermel head-fire ROS per fuel
         class to dead-fuel moisture (4 % to 0.95 x the fuel model's moisture of extinction, i.e. the spreading regime), live-herb
         moisture, 10 m wind, slope and the three learned multipliers.
         (A Sobol analysis of the full spatial model would need ~10^4-10^5 runs x 13-30 s per fire: infeasible.)
Representative fires (fixed rule, set before looking at sensitivity results): among training fires with an independent
perimeter and >= 1 test overpass in 24-72 h, (i) upland fire with the largest heather + bog share, (ii) lowland fire
with the largest envelope, (iii) the longest-burning remaining fire.
Outputs: 08_spread_model/results/generalisation/
Usage: python a4_generalisation.py cv|sens|unc|sobol [--final]
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, rasterio
from spread_common import Event, SM, FUEL_NAMES, NFUEL, RUN_DIR, SCHEME, FUEL_SCHEMES, evaluate, split
from m4_mtt_baseline import mtt
from m5_pooled_forecast import pool, event_weights

OUT = os.path.join(SM, "results", "generalisation"); os.makedirs(OUT, exist_ok=True)
EV = pd.read_csv(os.path.join(SM, "events", "events_spread.csv")).set_index("event_id")
EV["x"] = (EV.dom_x0 + EV.dom_x1) / 2; EV["y"] = (EV.dom_y0 + EV.dom_y1) / 2
COV = pd.read_csv(os.path.join(SM, "results", "event_covariates.csv")).set_index("event_id")
T_MAX = 24.0 + 48 + 24


def recon_rows():
    m = pd.read_json(os.path.join(RUN_DIR, "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d)
    rec = m[(m.task == "recon") & (m.model == "pinn_rothermel")].drop_duplicates("event_id", keep="last")
    rec = rec[~rec.event_id.map(EV.holdout)]
    return {int(r.event_id): (json.loads(r.params), event_weights(r.event_id)) for r in rec.itertuples()}


def forecast(e, P, forcing=None):
    tr, te = split(e, "forecast", 24.0)
    if forcing is not None: keep = e.forcing; e.forcing = forcing
    try:
        T = mtt(e, P, T_MAX, tr, "rothermel")
    finally:
        if forcing is not None: e.forcing = keep
    return T, evaluate(e, T, te, "forecast")


def done_keys(f, cols):
    if not os.path.exists(f): return set()
    d = pd.read_json(f, lines=True); return set(map(tuple, d[cols].values.tolist()))


def strategies(rows):
    ids = sorted(rows); xy = EV.loc[ids, ["x", "y"]].values
    from sklearn.cluster import KMeans
    blk = dict(zip(ids, KMeans(5, n_init=20, random_state=0).fit_predict(xy)))
    json.dump({str(k): int(v) for k, v in blk.items()}, open(os.path.join(OUT, "cv_blocks_kmeans5.json"), "w"))
    D = lambda a, b: np.hypot(EV.x[a] - EV.x[b], EV.y[a] - EV.y[b]) / 1000
    S = {"insample": lambda t: ids, "lofo": lambda t: [i for i in ids if i != t]}
    for km in (25, 50, 100):
        S[f"buffer{km}"] = (lambda km: lambda t: [i for i in ids if i != t and D(i, t) > km])(km)
    S["lozo"] = lambda t: [i for i in ids if EV.zone[i] != EV.zone[t]]
    S["block5"] = lambda t: [i for i in ids if blk[i] != blk[t]]
    return S


def run_cv(final=False):
    rows = recon_rows(); S = strategies(rows); f = os.path.join(OUT, "cv_metrics.jsonl"); done = done_keys(f, ["event_id", "strategy"])
    targets = list(rows) + ([int(i) for i in EV.index[EV.holdout & EV.tier.isin(["A", "A+"])]] if final else [])
    if final: S = {"temporal": lambda t: sorted(rows)}
    print(f"CV: {len(rows)} training fires with PINN reconstructions; strategies {list(S)}", flush=True)
    for eid in targets:
        todo = [s for s in S if (eid, s) not in done and (s == "temporal" or eid in rows)]
        if not todo: continue
        e = Event(eid)
        for s in todo:
            pool_ids = S[s](eid)
            if len(pool_ids) < 3:
                r = {"event_id": eid, "strategy": s, "n_pool": len(pool_ids), "burned_sorensen": np.nan}
            else:
                t0 = time.time(); T, m = forecast(e, pool([rows[i] for i in pool_ids]))
                r = {"event_id": eid, "strategy": s, "n_pool": len(pool_ids), **m, "seconds": round(time.time() - t0)}
            open(f, "a").write(json.dumps(r, default=float) + "\n")
            print(eid, s, r["n_pool"], f"{r.get('burned_sorensen', np.nan):.3f}", flush=True)


def representative(rows):
    m = pd.read_json(os.path.join(RUN_DIR, "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d)
    sb = m[(m.task == "forecast") & (m.model == "mtt_rothermel_SB") & (m.n_test_det > 0)].event_id.unique()
    c = EV.loc[[i for i in rows if i in set(sb)]]; c = c[c.perimeter_source.fillna("none") != "none"]
    up = c[c.zone == "upland"]; moor = (COV.share_heather + COV.share_bog).reindex(up.index)
    pick = [int(moor.idxmax())] if len(up) else []
    lo = c[(c.zone == "lowland") & ~c.index.isin(pick)]; pick += [int(lo.hull_area_ha.idxmax())] if len(lo) else []
    rest = c[~c.index.isin(pick)]; pick += [int(rest.duration_days.idxmax())] if len(rest) else []
    json.dump({"rule": "see a4_generalisation.py docstring", "fires": pick}, open(os.path.join(OUT, "representative_fires.json"), "w"), indent=1)
    return pick


def perturbed_forcing(e, ws, wd_deg, dm):
    f = e.forcing.copy(); a = np.radians(wd_deg)
    u, v = f.u10.values.copy(), f.v10.values.copy()
    f["u10"] = ws * (u * np.cos(a) - v * np.sin(a)); f["v10"] = ws * (u * np.sin(a) + v * np.cos(a))
    f["m"] = np.clip(f.m.values + dm, 1.0, None); return f


FACT = [("ln_adj_dominant", -np.log(2), np.log(2)), ("ln_c_w", -np.log(2), np.log(2)), ("ln_c_s", -np.log(2), np.log(2)),
        ("wind_speed_scale", 0.8, 1.2), ("wind_dir_offset_deg", -20.0, 20.0), ("moisture_offset_pp", -2.0, 2.0)]


def sens_run(e, base, dom, x):
    P = json.loads(json.dumps(base)); P["adj"][dom] *= float(np.exp(x[0])); P["c_w"] *= float(np.exp(x[1])); P["c_s"] *= float(np.exp(x[2]))
    T, m = forecast(e, P, perturbed_forcing(e, x[3], x[4], x[5]))
    return T, m


def run_sens():
    from SALib.sample import morris as ms
    from SALib.analyze import morris as ma
    rows = recon_rows(); reps = representative(rows); print("representative fires", reps, flush=True)
    prob = {"num_vars": len(FACT), "names": [n for n, _, _ in FACT], "bounds": [[a, b] for _, a, b in FACT]}
    for eid in reps:
        fo = os.path.join(OUT, f"sens_{eid}.json")
        if os.path.exists(fo): continue
        e = Event(eid); base = pool([rows[i] for i in rows if i != eid])
        w = event_weights(eid); dom = FUEL_NAMES[max(w, key=w.get)]
        x0 = np.array([0, 0, 0, 1.0, 0.0, 0.0]); T0, m0 = sens_run(e, base, dom, x0)
        res = {"event_id": eid, "dominant_fuel": dom, "base": m0, "oat": [], "morris": {}}
        for k, (nm, a, b) in enumerate(FACT):                                    # OAT: 4 levels per factor
            for v in np.linspace(a, b, 4):
                x = x0.copy(); x[k] = v; _, m = sens_run(e, base, dom, x)
                res["oat"].append({"factor": nm, "value": float(v), "burned_sorensen": m["burned_sorensen"], "burned_area_end_ha": m["burned_area_end_ha"]})
            print(eid, "OAT", nm, flush=True)
        X = ms.sample(prob, N=10, num_levels=4, seed=1); Y1, Y2 = [], []; freq = np.zeros(T0.shape, np.float32)
        for x in X:
            T, m = sens_run(e, base, dom, x); Y1.append(m["burned_sorensen"]); Y2.append(np.log(max(m["burned_area_end_ha"], 0.09)))
            freq += (T <= e.t_end)
        for lab, Y in [("burned_sorensen", np.array(Y1)), ("ln_burned_area", np.array(Y2))]:
            S = ma.analyze(prob, X, Y, num_levels=4, conf_level=0.95, seed=1)
            res["morris"][lab] = {k: [float(v) for v in S[k]] for k in ("mu_star", "mu_star_conf", "sigma")}
        res["morris"]["names"] = prob["names"]; res["n_morris_runs"] = len(X)
        np.savez_compressed(os.path.join(OUT, f"sens_map_{eid}.npz"), burn_freq=(freq / len(X)).astype(np.float16),
                            base_arrival=np.where(np.isfinite(T0), T0, -1).astype(np.float32), t_end=e.t_end)
        json.dump(res, open(fo, "w"), indent=1, default=float); print(eid, "sens done", flush=True)


def run_unc(B=40):
    from shapely import contains_xy
    from spread_common import footprint_raster
    rows = recon_rows(); reps = representative(rows); rng = np.random.default_rng(20261209)
    for eid in reps:
        fo = os.path.join(OUT, f"unc_{eid}.npz")
        if os.path.exists(fo): continue
        e = Event(eid); others = [i for i in rows if i != eid]
        T0, m0 = forecast(e, pool([rows[i] for i in others]))
        prof = dict(driver="GTiff", height=T0.shape[0], width=T0.shape[1], count=1, dtype="float32", crs="EPSG:27700", transform=e.tr, compress="deflate", nodata=np.inf)
        with rasterio.open(os.path.join(OUT, f"event_{eid}_forecast_pooledLOFO_arrival_h.tif"), "w", **prof) as o: o.write(T0.astype(np.float32), 1)
        cnt = np.zeros(T0.shape, np.float32); sk = []
        for b in range(B):
            P = pool([rows[i] for i in rng.choice(others, len(others), replace=True)])
            T, m = forecast(e, P); cnt += (T <= e.t_end); sk.append(m["burned_sorensen"])
        GX, GY = e.grid_km()
        obs = contains_xy(e.perimeter, GX * 1000 + e.cx, GY * 1000 + e.cy) if e.perimeter is not None else (footprint_raster(e, e.det) <= e.t_end)
        tr, _ = split(e, "forecast", 24.0)
        np.savez_compressed(fo, burn_prob=(cnt / B).astype(np.float16), observed=obs, seed_fp=footprint_raster(e, tr) < np.inf,
                            skill=np.array(sk), base_skill=m0["burned_sorensen"], t_end=e.t_end, x0=e.x0, y1=e.y1, B=B)
        print(eid, "unc done", f"skill {m0['burned_sorensen']:.3f} boot {np.percentile(sk, [2.5, 50, 97.5]).round(3)}", flush=True)


def run_sobol(N=2048):
    import rothermel as ro
    from SALib.sample import sobol as ss
    from SALib.analyze import sobol as sa
    names = ["dead_moisture_pct", "live_herb_pct", "wind10_ms", "slope_deg", "ln_adj", "ln_c_w", "ln_c_s"]
    prob = {"num_vars": 7, "names": names, "bounds": [[4, 25], [30, 120], [0, 12], [0, 30], [-np.log(3), np.log(3)], [-np.log(3), np.log(3)], [-np.log(3), np.log(3)]]}
    mg = np.arange(1, 40.01, 0.25); lh = np.arange(30, 121, 5.0); rows = []
    for k, fm in FUEL_SCHEMES[SCHEME]["fm"].items():
        if k == 0: continue
        mx = ro.FM[fm][9]                                    # dead-fuel moisture of extinction (%): sample the spreading regime only
        prob["bounds"][0] = [4.0, 0.95 * mx]; X = ss.sample(prob, N, calc_second_order=False, seed=1)
        R0g = np.array([ro.no_wind_no_slope(fm, mg, live_herb=h, live_woody=90.0)[0] for h in lh])        # (lh, mg)
        _, c = ro.no_wind_no_slope(fm, mg, live_herb=60.0, live_woody=90.0); waf = FUEL_SCHEMES[SCHEME]["waf"][k]
        from scipy.interpolate import RegularGridInterpolator
        R0 = RegularGridInterpolator((lh, mg), R0g)(np.c_[X[:, 1], X[:, 0]])
        U = X[:, 2] * 0.87 * waf * 196.85; tan = np.tan(np.radians(X[:, 3]))
        ros = R0 * np.exp(X[:, 4]) * (1 + np.exp(X[:, 5]) * c["C"] * U ** c["B"] * c["ratio"] ** -c["E"] + np.exp(X[:, 6]) * 5.275 * c["beta"] ** -0.3 * tan ** 2) * 0.018288
        Y = np.log10(np.maximum(ros, 1e-4))
        S = sa.analyze(prob, Y, calc_second_order=False, seed=1)
        for i, n in enumerate(names):
            rows.append({"fuel_code": k, "fuel": FUEL_NAMES[k], "fuel_model": fm, "moisture_of_extinction_pct": mx, "factor": n, "S1": S["S1"][i], "S1_conf": S["S1_conf"][i],
                         "ST": S["ST"][i], "ST_conf": S["ST_conf"][i], "share_extinguished": float((ros < 1e-4).mean())})
        print(FUEL_NAMES[k], fm, "ST", dict(zip(names, np.round(S["ST"], 2))), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sobol_point_ros.csv"), index=False)
    json.dump({"N": N, "n_eval_per_fuel": len(X), "bounds": dict(zip(names, prob["bounds"])), "dead_moisture_upper": "0.95 x moisture of extinction of each fuel model",
               "output": "log10 head-fire ROS (km/h), floor 1e-4"},
              open(os.path.join(OUT, "sobol_point_ros_design.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["cv", "sens", "unc", "sobol"]); ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    {"cv": lambda: run_cv(a.final), "sens": run_sens, "unc": run_unc, "sobol": run_sobol}[a.what]()
