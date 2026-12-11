"""POST-HOC control requested by all three simulated reviewers (not part of the frozen analysis).

One-parameter global rescaling of standard Rothermel: R = g * R0 [1 + phi_w + phi_s] for every fuel (a_f = g, c_w = c_s = 1),
same MTT forecast, seed (24 h) and scoring as a5_holdout.py, which is imported unchanged (the frozen scripts are not modified).
g is chosen ONLY from training fires: the value at which the median log growth ratio ln((pred+1)/(obs+1)) is zero,
interpolated in ln g over a grid. Training fires use leave-one-fire-out g (g fitted on the other 38); hold-out fires use g
fitted on all 39 training fires. Outputs -> 08_spread_model/results/post_hoc/global_scale/.
Usage: python c1_global_scale.py run | summary
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import a5_holdout as A                                    # sets the frozen configuration (le / cfd / schedule) before spread_common loads
import numpy as np, pandas as pd
from spread_common import FUEL_NAMES, NFUEL
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import wilcoxon

OUT = os.path.join(A.SM, "results", "post_hoc", "global_scale"); os.makedirs(OUT, exist_ok=True)
GRID = [0.07, 0.1, 0.15, 0.22, 0.33, 0.5, 0.75]
GF, FF = os.path.join(OUT, "grid_training.csv"), os.path.join(OUT, "final_forecasts.csv")


def score(eid, gs, split_name):
    e = A.Event(eid); tr, te = A.split(e, "forecast", A.TC, A.HOR)
    if not len(te): return []
    FPall = A.footprint_raster(e, e.det); S0 = A.footprint_raster(e, tr) <= A.TC; rows = []
    for g in gs:
        P = {"adj": {FUEL_NAMES[k]: g for k in range(1, NFUEL)}, "c_w": 1.0, "c_s": 1.0}
        T = A.mtt(e, P, A.T_MAX, tr, "rothermel"); ev_ = A.evaluate(e, T, te, "forecast")
        rows.append({"event_id": eid, "split": split_name, "g": g, **{k: ev_[k] for k in A.KEEP}, **A.extra(T, te, FPall, S0)[0]})
    return rows


def lr(d): return np.log((d.pred_growth_ha + 1) / (d.obs_growth_ha + 1))


def fit_g(grid, ids):
    """g at which the median log growth ratio over `ids` crosses zero (linear in ln g); clipped to the grid."""
    med = np.array([np.median(lr(grid[(grid.g == g) & grid.event_id.isin(ids)])) for g in GRID]); lg = np.log(GRID)
    if med[0] > 0: return GRID[0]
    if med[-1] < 0: return GRID[-1]
    k = int(np.argmax(med >= 0)); return float(np.exp(np.interp(0.0, med[k - 1:k + 1], lg[k - 1:k + 1])))


def run():
    train = sorted(pd.read_csv(A.CAL).event_id.unique()); hold = json.load(open(A.FREEZE))["holdout_ids"]
    if not os.path.exists(GF):
        with ProcessPoolExecutor(6) as ex:
            rows = [r for rs in ex.map(score, train, [GRID] * len(train), ["training"] * len(train)) for r in rs]
        pd.DataFrame(rows).to_csv(GF, index=False); print("grid done", flush=True)
    grid = pd.read_csv(GF)
    g_loo = {eid: fit_g(grid, [i for i in train if i != eid]) for eid in train}; g_all = fit_g(grid, train)
    jobs = [(eid, [g_loo[eid]], "training") for eid in train] + [(eid, [g_all], "holdout") for eid in hold]
    with ProcessPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(score, *zip(*jobs)) for r in rs]
    pd.DataFrame(rows).to_csv(FF, index=False)
    json.dump({"g_all_training": g_all, "g_loo_range": [min(g_loo.values()), max(g_loo.values())], "grid": GRID}, open(os.path.join(OUT, "g_fit.json"), "w"), indent=1)
    print("final done; g_all", round(g_all, 3), flush=True)


def summary():
    fin = pd.read_csv(FF); rng = np.random.default_rng(A.SEED); S = {"note": "post hoc, exploratory; not a pre-declared endpoint", **json.load(open(os.path.join(OUT, "g_fit.json")))}
    for split_name, ref in (("training", pd.read_csv(A.CAL)), ("holdout", pd.read_csv(A.TEST))):
        g = fin[fin.split == split_name].assign(model="global_scale")
        d = pd.concat([ref[ref.model.isin(["persistence", "standard_rothermel", "calibrated_rothermel"])], g], ignore_index=True)
        ids = sorted(g.event_id); d = d[d.event_id.isin(ids)]; out = {"n": len(ids), "by_model": {}}
        for m, x in d.groupby("model"):
            out["by_model"][m] = {"median_growth_ratio": float(np.exp(np.median(lr(x)))), "growth_sorensen": float(x.growth_sorensen.mean()),
                                  "burned_sorensen": float(x.burned_sorensen.mean()), "false_alarm_ha": float(x.false_alarm_ha.mean())}
        P = d.pivot_table(index="event_id", columns="model", values=["growth_sorensen", "burned_sorensen"])
        a = d.set_index(["event_id", "model"]); absl = lambda m: np.abs(lr(a.xs(m, level="model"))).reindex(ids)
        pairs = {"growth_sorensen": P["growth_sorensen"]["calibrated_rothermel"] - P["growth_sorensen"]["global_scale"],
                 "burned_sorensen": P["burned_sorensen"]["calibrated_rothermel"] - P["burned_sorensen"]["global_scale"],
                 "abs_log_growth_ratio": absl("calibrated_rothermel") - absl("global_scale")}
        out["calibrated_minus_global"] = {}
        for k, v in pairs.items():
            v = v.dropna().values; bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            out["calibrated_minus_global"][k] = {"mean": float(v.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                 "calibrated_better": int((v < 0).sum() if k.startswith("abs") else (v > 0).sum()), "n": len(v),
                                                 "wilcoxon_p_two_sided": float(wilcoxon(v).pvalue) if np.any(v != 0) else 1.0}
        S[split_name] = out
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1); print(json.dumps(S, indent=1))


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
