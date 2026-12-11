"""M5 (central experiment, RQ1/RQ3): forecast with spread parameters learned by the PINN on OTHER fires.

For each training event e (leave-one-event-out):
  1. take the PINN reconstruction parameters of every other training event (metrics.jsonl, task=recon, model=pinn);
  2. pool them: r_fuel = exp(weighted mean of log r), weights = burned area of that fuel class in each event's PINN
     reconstruction (a class that barely burned tells us nothing about its spread rate); a_w, a_s, k = weighted
     medians with weights = burned area;
  3. run the forward minimum-travel-time model for e's forecast task (start from detections up to 24 h, predict 24-72 h)
     with the pooled parameters -> model "mtt_pinn_pooled_LOO", scored by the shared evaluator.
Also writes 08_spread_model/pinn/pooled_parameters_all.json (pooled over ALL training events = the UK fuel table,
Table 4 of the paper; bootstrap over events gives its uncertainty, see --bootstrap).
Usage: python m5_pooled_forecast.py [--bootstrap 1000]
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, rasterio
from spread_common import Event, SM, FUEL_NAMES, NFUEL, RUN_DIR, fuel_raster, evaluate, split
from m4_mtt_baseline import mtt

P_DIR = RUN_DIR


def event_weights(eid):
    """Burned area (ha) per fuel class in the event's PINN reconstruction."""
    with rasterio.open(os.path.join(P_DIR, f"event_{eid}_recon_pinn_rothermel_s0_arrival_h.tif")) as s: T = s.read(1)
    fuel = fuel_raster(eid)
    ev = pd.read_csv(os.path.join(SM, "events/events_spread.csv")).set_index("event_id").loc[eid]
    burned = T <= (ev.t_end_h + 12)
    return {k: float((burned & (fuel == k)).sum() * 0.09) for k in range(1, NFUEL)}


def pool(rows):
    """rows: list of (params dict, weights dict). Returns pooled params in the m4 format."""
    out = {"form": "rothermel", "adj": {}}
    for k in range(1, NFUEL):
        nm = FUEL_NAMES[k]
        w = np.array([wt[k] for _, wt in rows]); v = np.log([p["adj"][nm] for p, _ in rows])
        out["adj"][nm] = float(np.exp((w * v).sum() / w.sum())) if w.sum() > 0 else 1.0
    tot = np.array([sum(wt.values()) for _, wt in rows])
    for key in ("c_w", "c_s"):
        v = np.array([p[key] for p, _ in rows]); o = np.argsort(v); c = np.cumsum(tot[o]) / tot.sum()
        out[key] = float(v[o][np.searchsorted(c, 0.5)])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--interim", action="store_true", help="early check while the batch runs: separate output files, nothing final written")
    a = ap.parse_args(); MF = "metrics_interim.jsonl" if a.interim else "metrics.jsonl"
    m = pd.read_json(os.path.join(P_DIR, "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d)
    ev = pd.read_csv(os.path.join(SM, "events/events_spread.csv")).set_index("event_id")
    rec = m[(m.task == "recon") & (m.model == "pinn_rothermel")].drop_duplicates("event_id", keep="last")
    rec = rec[~rec.event_id.map(ev.holdout)]                                          # never pool hold-out events
    rows = {r.event_id: (json.loads(r.params), event_weights(r.event_id)) for r in rec.itertuples()}
    print(f"PINN reconstructions available: {len(rows)} training events", flush=True)

    allp = pool(list(rows.values()))
    res = {"n_events": len(rows), "pooled": allp}
    if a.bootstrap:
        rng = np.random.default_rng(0); ids = list(rows); bs = []
        for _ in range(a.bootstrap):
            bs.append(pool([rows[i] for i in rng.choice(ids, len(ids), replace=True)]))
        res["ci95"] = {"adj": {nm: [float(np.percentile([b["adj"][nm] for b in bs], q)) for q in (2.5, 97.5)] for nm in allp["adj"]},
                       **{k: [float(np.percentile([b[k] for b in bs], q)) for q in (2.5, 97.5)] for k in ("c_w", "c_s")}}
        res["burned_ha_by_fuel"] = {FUEL_NAMES[k]: float(sum(wt[k] for _, wt in rows.values())) for k in range(1, NFUEL)}
    json.dump(res, open(os.path.join(P_DIR, "pooled_parameters_interim.json" if a.interim else "pooled_parameters_all.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:1500], flush=True)

    mf = os.path.join(P_DIR, MF)
    done = set(zip(m.event_id, m.model)) if not a.interim else (set(zip(*pd.read_json(mf, lines=True)[["event_id", "model"]].T.values)) if os.path.exists(mf) else set())
    for eid in rows:
        if (eid, "mtt_rothermel_pinn_pooled_LOO") in done: continue
        P = pool([rows[i] for i in rows if i != eid])
        e = Event(eid); tr, te = split(e, "forecast", 24.0)
        t0 = time.time(); T = mtt(e, P, 24.0 + 48 + 24, tr, "rothermel")
        r = {"event_id": int(eid), "model": "mtt_rothermel_pinn_pooled_LOO", **evaluate(e, T, te, "forecast"), "fit_seconds": round(time.time() - t0),
             "params": json.dumps(P)}
        open(mf, "a").write(json.dumps(r) + chr(10))
        print(eid, f"burned_sorensen {r['burned_sorensen']:.2f} hit {r['hit_rate']:.2f} false_alarm {r['false_alarm_ha']:.0f} ha", flush=True)
