"""RQ3 (terrain wind) re-scored on new growth, training fires only (2026-12-10).
The terrain-wind (cfd) forecasts are taken from results/holdout/calib_training.csv. This script re-runs the same forecasts with
uniform ERA5-Land wind:
  standard   = saved raster baselines_le_uniformwind/event_<id>_forecast_mtt_rothermel_SB_arrival_h.tif
  calibrated = MTT with parameters pooled leave-one-fire-out from the uniform-wind reconstructions (pinn_le_uniformwind)
Scores: growth Sørensen and |ln growth ratio| (as in a6_endpoints). Paired tests by zone, BH-FDR within each metric.
A reproduction check against the logged uniform-wind burned Sørensen is included.
Usage: python a7_wind_growth.py
"""
import os, json
os.environ["SPREAD_FUEL"] = "le"; os.environ["SPREAD_WIND"] = "uniform"; os.environ["SPREAD_CURING"] = "schedule"
import spread_common                                   # imported first, so RUN_DIR and wind are the uniform-wind ones
import a5_holdout as A                                 # its env override does not affect the already-imported spread_common
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

assert spread_common.WIND == "uniform" and A.RUN_DIR.endswith("pinn_le_uniformwind"), "wrong configuration"
BASE = os.path.join(A.SM, "baselines_le_uniformwind")
OUTC, OUTJ = os.path.join(A.OUT, "wind_growth_training.csv"), os.path.join(A.OUT, "wind_growth_training.json")


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); run = 1.0
    for r in range(len(p) - 1, -1, -1): run = min(run, p[o[r]] * len(p) / (r + 1)); q[o[r]] = run
    return q.tolist()


def run():
    rows = A.recon_rows(); out = []
    for eid in sorted(rows):
        e = A.Event(eid); tr, te = A.split(e, "forecast", A.TC, A.HOR)
        if not len(te): continue
        FPall = A.footprint_raster(e, e.det); S0 = A.footprint_raster(e, tr) <= A.TC
        T = {"standard_rothermel": A.read_tif(os.path.join(BASE, f"event_{eid}_forecast_mtt_rothermel_SB_arrival_h.tif")),
             "calibrated_rothermel": A.mtt(e, A.pool([rows[i] for i in rows if i != eid]), A.T_MAX, tr, "rothermel")}
        for name, Tm in T.items():
            ev_ = A.evaluate(e, Tm, te, "forecast")
            out.append({"event_id": eid, "zone": A.EV.zone[eid], "model": name, "wind": "uniform", **{k: ev_[k] for k in A.KEEP}, **A.extra(Tm, te, FPall, S0)[0]})
        print(eid, " ".join(f"{r['model'][:5]} {r['burned_sorensen']:.2f}/{r['growth_sorensen']:.2f}" for r in out[-2:]), flush=True)
    df = pd.DataFrame(out); df.to_csv(OUTC, index=False); return df


def compare(u):
    c = pd.read_csv(A.CAL); c = c[c.model.isin(["standard_rothermel", "calibrated_rothermel"])].assign(wind="cfd")
    d = pd.concat([c, u], ignore_index=True); d["abs_lgr"] = np.log((d.pred_growth_ha + 1) / (d.obs_growth_ha + 1)).abs()
    lg = pd.read_json(os.path.join(A.RUN_DIR, "metrics.jsonl"), lines=True)
    lg = lg[(lg.task == "forecast") & (lg.seed.fillna(0) == 0)].drop_duplicates(["event_id", "model"], keep="last").set_index(["event_id", "model"]).burned_sorensen
    repro = {m: float(np.nanmax(np.abs(g.burned_sorensen.values - np.array([lg.get((i, A.LOGGED[m]), np.nan) for i in g.event_id]))))
             for m, g in u.groupby("model")}
    res = []
    for metric, better in [("growth_sorensen", 1), ("abs_lgr", -1), ("burned_sorensen", 1)]:
        block = []
        for model in ["standard_rothermel", "calibrated_rothermel"]:
            w = d[d.model == model].pivot_table(index=["event_id", "zone"], columns="wind", values=metric).dropna().reset_index()
            for zone in ["all", "lowland", "upland"]:
                x = w if zone == "all" else w[w.zone == zone]; diff = x.cfd - x.uniform
                p = float(wilcoxon(x.cfd, x.uniform, zero_method="zsplit").pvalue) if (diff != 0).any() else 1.0
                rng = np.random.default_rng(A.SEED); bt = [diff.values[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
                block.append(dict(metric=metric, model=model, zone=zone, n=len(x), cfd=float(x.cfd.mean()), uniform=float(x.uniform.mean()),
                                  diff=float(diff.mean()), ci95=np.percentile(bt, [2.5, 97.5]).round(4).tolist(), p=p, cfd_better=int((better * diff > 0).sum())))
        for b, q in zip(block, bh([b["p"] for b in block])): b["q_bh"] = q
        res += block
    json.dump({"reproduction_max_abs_diff_burned_sorensen": repro, "comparisons": res}, open(OUTJ, "w"), indent=1)
    for r in res: print(f"{r['metric'][:8]:>8} {r['model'][:5]} {r['zone']:<7} n={r['n']} {r['diff']:+.4f} {r['ci95']} q={r['q_bh']:.3g} better {r['cfd_better']}/{r['n']}")
    print("reproduction:", repro)


if __name__ == "__main__":
    compare(pd.read_csv(OUTC) if os.path.exists(OUTC) else run())
