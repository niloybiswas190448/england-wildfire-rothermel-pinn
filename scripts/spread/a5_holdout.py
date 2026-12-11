"""A5: frozen temporal hold-out test (RQ1), persistence baseline, growth-only skill and split-conformal regions.

calib   Training fires (2012-24) with test detections in 24-72 h. Four forecasts from the 24 h seed:
          persistence           no spread after 24 h (the seed footprints only)
          standard_rothermel    Scott & Burgan models, adj = c_w = c_s = 1 (as m4)
          calibrated_rothermel  parameters pooled from the OTHER training fires (leave-one-fire-out, as m5; re-run and checked)
          data_only             the saved data-only network forecast (m3 --no-physics)
        Metrics: burned Sorensen, hit rate, false alarm (spread_common.evaluate, unchanged) plus
          growth_sorensen   Sorensen of {T <= t} and {VIIRS footprints by t}, both restricted to cells OUTSIDE the 24 h seed,
                            mean over test overpasses (skill on new spread only; persistence scores 0 when growth is observed)
          dist_score_m      90th percentile distance from observed new-burn cells (by the last test overpass) to the nearest
                            predicted burned cell: the conformal score for a spatial region
          log_area_ratio    ln((predicted + 1 ha) / (observed + 1 ha)) burned area at the last test overpass
        -> results/holdout/calib_training.csv, calib_summary.json
freeze  FREEZE.json: SHA-256 of every scripts/spread/*.py and of the event table, pooled parameters from all training fires,
        alpha = 0.10, split-conformal radius r = k-th smallest dist_score (k = ceil((n+1)(1-alpha))) and area quantile, per model.
        Refused once hold-out results exist.
test    Hold-out fires (start >= 2025-01-01, tier A/A+), run ONCE with the frozen settings; refused if any script hash changed.
        Region = cells within r of the predicted burned area. Covered if dist_score <= r.
        -> results/holdout/holdout_metrics.csv, holdout_summary.json, rasters/
Usage: python a5_holdout.py calib|freeze|test
"""
import os, sys, json, glob, hashlib, time, argparse, math
os.environ["SPREAD_FUEL"] = "le"; os.environ["SPREAD_WIND"] = "cfd"; os.environ["SPREAD_CURING"] = "schedule"   # frozen configuration
import numpy as np, pandas as pd, rasterio
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon
from spread_common import Event, SM, RUN_DIR, evaluate, split, footprint_raster
from m4_mtt_baseline import mtt
from m5_pooled_forecast import pool, event_weights

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SM, "results", "holdout"); RAS = os.path.join(OUT, "rasters"); os.makedirs(RAS, exist_ok=True)
EVF = os.path.join(SM, "events", "events_spread.csv")
EV = pd.read_csv(EVF).set_index("event_id")
TC, HOR = 24.0, 48.0; T_MAX = TC + HOR + 24; ALPHA = 0.10; Q_DIST = 90; SEED = 20261211
CAL, FREEZE, TEST = os.path.join(OUT, "calib_training.csv"), os.path.join(OUT, "FREEZE.json"), os.path.join(OUT, "holdout_metrics.csv")
KEEP = ["burned_sorensen", "hit_rate", "early_rate", "false_alarm_ha", "final_sorensen", "n_test_det", "n_test_overpasses"]
MODELS = ["persistence", "standard_rothermel", "calibrated_rothermel", "data_only"]
LOGGED = {"standard_rothermel": "mtt_rothermel_SB", "calibrated_rothermel": "mtt_rothermel_pinn_pooled_LOO", "data_only": "dataonly"}


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def recon_rows():
    m = pd.read_json(os.path.join(RUN_DIR, "metrics.jsonl"), lines=True)
    m = m[m.seed.fillna(0) == 0]
    rec = m[(m.task == "recon") & (m.model == "pinn_rothermel")].drop_duplicates("event_id", keep="last")
    rec = rec[~rec.event_id.map(EV.holdout).astype(bool)]
    return {int(r.event_id): (json.loads(r.params), event_weights(r.event_id)) for r in rec.itertuples()}


def read_tif(f):
    with rasterio.open(f) as s: return s.read(1).astype(np.float64)


def forecasts(e, tr, P, dataonly_tif):
    T = {"persistence": footprint_raster(e, tr),
         "standard_rothermel": mtt(e, None, T_MAX, tr, "rothermel"),
         "calibrated_rothermel": mtt(e, P, T_MAX, tr, "rothermel")}
    if dataonly_tif and os.path.exists(dataonly_tif): T["data_only"] = read_tif(dataonly_tif)
    return T


def extra(T, te, FPall, S0):
    sor = []
    for t in np.sort(te.t_h.unique()):
        A, B = (T <= t) & ~S0, (FPall <= t) & ~S0
        if A.sum() + B.sum(): sor.append(2 * (A & B).sum() / (A.sum() + B.sum()))
    t_last = te.t_h.max(); A = T <= t_last; Bobs = FPall <= t_last; Bg = Bobs & ~S0
    d = distance_transform_edt(~A) * 30.0 if A.any() else np.full(A.shape, np.inf)
    return {"growth_sorensen": float(np.mean(sor)) if sor else np.nan, "n_growth_times": len(sor),
            "obs_growth_ha": float(Bg.sum() * 0.09), "pred_growth_ha": float((A & ~S0).sum() * 0.09),
            "obs_area_ha": float(Bobs.sum() * 0.09), "pred_area_ha": float(A.sum() * 0.09),
            "dist_score_m": float(np.percentile(d[Bg], Q_DIST)) if Bg.any() else 0.0,
            "log_area_ratio": float(np.log((A.sum() * 0.09 + 1) / (Bobs.sum() * 0.09 + 1)))}, d


def clusters(ids, days=30):
    """Fires whose 30 m domains overlap and whose starts lie within `days` of each other form one cluster (re-burns and
    split detections of one fire complex). Statistics resample clusters, not events, so near-duplicates are not counted twice."""
    from shapely.geometry import box
    ids = [int(i) for i in ids]; par = {i: i for i in ids}
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    B = {i: box(EV.dom_x0[i], EV.dom_y0[i], EV.dom_x1[i], EV.dom_y1[i]) for i in ids}; S = pd.to_datetime(EV.start, utc=True)
    for x in ids:
        for y in ids:
            if x < y and B[x].intersects(B[y]) and abs((S[x] - S[y]).days) <= days: par[find(x)] = find(y)
    return {i: find(i) for i in ids}


def paired(df, a, b, metric):
    w = df.pivot(index="event_id", columns="model", values=metric)
    if a not in w or b not in w: return None
    x = (w[a] - w[b]).dropna()
    if len(x) < 3: return None
    rng = np.random.default_rng(SEED); bs = [rng.choice(x.values, len(x)).mean() for _ in range(5000)]
    cl = clusters(x.index); g = pd.Series(x.values, index=[cl[i] for i in x.index]); keys = g.index.unique()
    rng = np.random.default_rng(SEED); bc = [g.loc[rng.choice(keys, len(keys))].mean() for _ in range(5000)]
    return {"a": a, "b": b, "metric": metric, "n": int(len(x)), "n_clusters": int(len(keys)), "mean_a": float(w.loc[x.index, a].mean()),
            "mean_b": float(w.loc[x.index, b].mean()), "diff": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "ci95_cluster": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
            "wilcoxon_p": float(wilcoxon(x).pvalue) if (x != 0).any() else 1.0,
            "wilcoxon_p_cluster_means": float(wilcoxon(g.groupby(level=0).mean()).pvalue) if (g != 0).any() and len(keys) > 2 else np.nan,
            "wins": int((x > 0).sum()), "ties": int((x == 0).sum())}


def summarise(df):
    S = {"n_fires": int(df.event_id.nunique()), "by_model": {}, "paired": []}
    for m, g in df.groupby("model"):
        S["by_model"][m] = {k: float(g[k].mean()) for k in ["burned_sorensen", "growth_sorensen", "hit_rate", "false_alarm_ha"]} | \
                           {"false_alarm_ha_median": float(g.false_alarm_ha.median()), "n": int(len(g))}
    for a, b in [("calibrated_rothermel", "standard_rothermel"), ("calibrated_rothermel", "persistence"), ("standard_rothermel", "persistence"),
                 ("calibrated_rothermel", "data_only"), ("data_only", "persistence")]:
        for metric in ["burned_sorensen", "growth_sorensen"]:
            r = paired(df, a, b, metric)
            if r: S["paired"].append(r)
    return S


def cmd_calib():
    rows = recon_rows(); out = []
    for eid in sorted(rows):
        e = Event(eid); tr, te = split(e, "forecast", TC, HOR)
        if not len(te): continue
        P = pool([rows[i] for i in rows if i != eid])
        FPall = footprint_raster(e, e.det); S0 = footprint_raster(e, tr) <= TC
        for name, T in forecasts(e, tr, P, os.path.join(RUN_DIR, f"event_{eid}_forecast_dataonly_s0_arrival_h.tif")).items():
            ev_ = evaluate(e, T, te, "forecast")
            out.append({"event_id": eid, "zone": EV.zone[eid], "model": name, **{k: ev_[k] for k in KEEP}, **extra(T, te, FPall, S0)[0]})
        print(eid, " ".join(f"{r['model'][:5]} {r['burned_sorensen']:.2f}/{r['growth_sorensen']:.2f}" for r in out[-4:]), flush=True)
    df = pd.DataFrame(out); df.to_csv(CAL, index=False)
    lg = pd.read_json(os.path.join(RUN_DIR, "metrics.jsonl"), lines=True)
    lg = lg[(lg.task == "forecast") & (lg.seed.fillna(0) == 0)].drop_duplicates(["event_id", "model"], keep="last").set_index(["event_id", "model"]).burned_sorensen
    chk = {m: float(np.nanmax(np.abs(df[df.model == m].set_index("event_id").burned_sorensen.values -
                                     np.array([lg.get((i, lm), np.nan) for i in df[df.model == m].event_id]))))
           for m, lm in LOGGED.items() if (df.model == m).any()}
    S = summarise(df); S["reproduction_max_abs_diff_vs_logged_runs"] = chk
    json.dump(S, open(os.path.join(OUT, "calib_summary.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))


def cmd_freeze():
    if os.path.exists(TEST): sys.exit("hold-out results exist: the freeze cannot be changed")
    c = pd.read_csv(CAL); rows = recon_rows(); conf = {}
    for m, g in c.groupby("model"):
        n = len(g); k = math.ceil((n + 1) * (1 - ALPHA))
        conf[m] = {"n_cal": n, "k": k, "radius_m": float(np.sort(g.dist_score_m.values)[k - 1]) if k <= n else float("inf"),
                   "abs_log_area_q": float(np.sort(np.abs(g.log_area_ratio.values))[k - 1]) if k <= n else float("inf")}
    P = pool(list(rows.values()))
    ref = json.load(open(os.path.join(RUN_DIR, "pooled_parameters_all.json")))["pooled"]
    assert abs(P["c_w"] - ref["c_w"]) < 1e-9 and all(abs(P["adj"][k] - ref["adj"][k]) < 1e-9 for k in ref["adj"]), "pooled parameters differ from m5"
    F = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": {"SPREAD_FUEL": "le", "SPREAD_WIND": "cfd", "SPREAD_CURING": "schedule",
         "tc_h": TC, "horizon_h": HOR, "alpha": ALPHA, "dist_quantile": Q_DIST, "bootstrap_seed": SEED},
         "n_training_fires_pooled": len(rows), "pooled_all": P, "conformal": conf,
         "holdout_ids": [int(i) for i in EV.index[EV.holdout & EV.tier.isin(["A", "A+"])]],
         "sha256": {os.path.basename(f): sha(f) for f in sorted(glob.glob(os.path.join(HERE, "*.py")))} | {"events_spread.csv": sha(EVF)}}
    json.dump(F, open(FREEZE, "w"), indent=1); print(json.dumps({k: F[k] for k in ["frozen_utc", "conformal", "holdout_ids"]}, indent=1))


def cmd_test():
    if os.path.exists(TEST): sys.exit("the hold-out test has already been run; it is run once only")
    F = json.load(open(FREEZE))
    changed = [f for f, h in F["sha256"].items() if sha(os.path.join(HERE, f) if f.endswith(".py") else EVF) != h]
    if changed: sys.exit(f"scripts changed since the freeze: {changed}")
    import m3_pinn; m3_pinn.OUT = RAS                     # data-only network forecasts go to the hold-out folder, not the training run
    P = F["pooled_all"]; out, skipped = [], []
    for eid in F["holdout_ids"]:
        e = Event(eid); tr, te = split(e, "forecast", TC, HOR)
        if not len(te): skipped.append({"event_id": eid, "reason": "no VIIRS detections in 24-72 h"}); continue
        m3_pinn.run(eid, task="forecast", physics=False, seed=0, verbose=False)
        FPall = footprint_raster(e, e.det); S0 = footprint_raster(e, tr) <= TC
        for name, T in forecasts(e, tr, P, os.path.join(RAS, f"event_{eid}_forecast_dataonly_s0_arrival_h.tif")).items():
            ev_ = evaluate(e, T, te, "forecast"); x, d = extra(T, te, FPall, S0); r_m = F["conformal"].get(name, {}).get("radius_m", np.nan)
            q = F["conformal"].get(name, {}).get("abs_log_area_q", np.nan)
            out.append({"event_id": eid, "zone": EV.zone[eid], "model": name, **{k: ev_[k] for k in KEEP}, **x,
                        "conformal_radius_m": r_m, "region_ha": float((d <= r_m).sum() * 0.09) if np.isfinite(r_m) else np.nan,
                        "region_covers": bool(x["dist_score_m"] <= r_m), "area_interval_covers": bool(abs(x["log_area_ratio"]) <= q)})
            if name in ("standard_rothermel", "calibrated_rothermel"):
                prof = dict(driver="GTiff", height=T.shape[0], width=T.shape[1], count=1, dtype="float32", crs="EPSG:27700", transform=e.tr, compress="deflate")
                with rasterio.open(os.path.join(RAS, f"event_{eid}_forecast_{name}_arrival_h.tif"), "w", **prof) as o: o.write(T.astype(np.float32), 1)
        print(eid, " ".join(f"{r['model'][:5]} {r['burned_sorensen']:.2f}/{r['growth_sorensen']:.2f}" for r in out[-4:]), flush=True)
    df = pd.DataFrame(out); df.to_csv(TEST, index=False)
    S = summarise(df); S["clusters"] = {str(k): int(v) for k, v in clusters(df.event_id.unique()).items()}
    S["skipped"] = skipped; S["frozen_utc"] = F["frozen_utc"]; S["run_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    S["conformal_coverage"] = {m: {"region": float(g.region_covers.mean()), "area_interval": float(g.area_interval_covers.mean()), "n": int(len(g)),
                                   "region_ha_median": float(g.region_ha.median()), "obs_area_ha_median": float(g.obs_area_ha.median())}
                               for m, g in df.groupby("model")}
    json.dump(S, open(os.path.join(OUT, "holdout_summary.json"), "w"), indent=1); print(json.dumps(S, indent=1))


def cmd_summary():
    """Recompute calib_summary.json (and holdout_summary.json's paired block, if the test exists) from the CSVs."""
    c = pd.read_csv(CAL); S = summarise(c); S["clusters"] = {str(k): int(v) for k, v in clusters(c.event_id.unique()).items()}
    old = json.load(open(os.path.join(OUT, "calib_summary.json"))) if os.path.exists(os.path.join(OUT, "calib_summary.json")) else {}
    S["reproduction_max_abs_diff_vs_logged_runs"] = old.get("reproduction_max_abs_diff_vs_logged_runs")
    json.dump(S, open(os.path.join(OUT, "calib_summary.json"), "w"), indent=1); print(json.dumps(S["paired"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["calib", "freeze", "test", "summary"]); a = ap.parse_args()
    {"calib": cmd_calib, "freeze": cmd_freeze, "test": cmd_test, "summary": cmd_summary}[a.what]()
