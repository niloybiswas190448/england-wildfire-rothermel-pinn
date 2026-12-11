"""Pre-declared endpoints for the frozen hold-out test (written 2026-12-10 from TRAINING results only, before a5 freeze).
This file is hashed by `a5_holdout.py freeze`, so the endpoint definitions cannot change after the freeze.

  E1 (primary)   growth bias: g = ln((pred_growth_ha + 1) / (obs_growth_ha + 1)) at the last test overpass.
                 Test: |g| calibrated < |g| standard (paired, one-sided Wilcoxon), effect = median difference.
  E2 (primary)   growth Sørensen (new burn outside the 24 h seed): calibrated - standard > 0 (paired, one-sided Wilcoxon).
                 E1 and E2 are Holm-adjusted together.
  E3 (secondary) burned Sørensen vs no-growth persistence, overall and by observed-growth class
                 (cut-points frozen from training terciles: GROWTH_CUTS_HA).
  E4 (secondary) false-alarm area (ha), calibrated vs standard.
  Uncertainty: fire-level and cluster-level bootstrap (2,000 resamples, seed 20261211).
Usage: python a6_endpoints.py training|holdout
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "08_spread_model", "results", "holdout")
SEED, B = 20261211, 2000
GROWTH_CUTS_HA = (10.86, 73.65)   # training terciles of observed post-24 h growth (ha); fixed here, see __main__ check


def boot(diff, groups, rng):
    diff, groups = np.asarray(diff), np.asarray(groups)
    u = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in u}
    fire = [np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(B)]
    clus = [np.mean(np.concatenate([diff[idx[g]] for g in rng.choice(u, len(u))])) for _ in range(B)]
    return np.percentile(fire, [2.5, 97.5]).tolist(), np.percentile(clus, [2.5, 97.5]).tolist()


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj.tolist()


def growth_class(x):
    return np.where(x < GROWTH_CUTS_HA[0], "low", np.where(x < GROWTH_CUTS_HA[1], "mid", "high"))


def main(which):
    csv, js = {"training": ("calib_training.csv", "calib_summary.json"), "holdout": ("holdout_metrics.csv", "holdout_summary.json")}[which]
    d = pd.read_csv(os.path.join(RES, csv)); cl = {int(k): v for k, v in json.load(open(os.path.join(RES, js))).get("clusters", {}).items()}
    d["log_growth_ratio"] = np.log((d.pred_growth_ha + 1) / (d.obs_growth_ha + 1))
    w = d.pivot_table(index="event_id", columns="model", values=["log_growth_ratio", "growth_sorensen", "burned_sorensen", "false_alarm_ha", "obs_growth_ha"])
    grp = np.array([cl.get(int(e), int(e)) for e in w.index]); rng = np.random.default_rng(SEED); out = {"set": which, "n_fires": len(w)}
    C, S, P = "calibrated_rothermel", "standard_rothermel", "persistence"
    lg = w["log_growth_ratio"][[C, S]].dropna(); g1 = np.array([cl.get(int(e), int(e)) for e in lg.index])
    a, b = lg[C].abs(), lg[S].abs()
    e1 = dict(n=len(lg), median_log_ratio_cal=float(lg[C].median()), median_log_ratio_std=float(lg[S].median()),
              median_ratio_cal=float(np.exp(lg[C].median())), median_ratio_std=float(np.exp(lg[S].median())),
              mean_abs_diff=float((a - b).mean()), p=float(wilcoxon(a, b, alternative="less", zero_method="zsplit").pvalue), wins=int((a < b).sum()))
    e1["ci95_fire"], e1["ci95_cluster"] = boot(a - b, g1, rng)
    m = w["growth_sorensen"][[C, S]].dropna(); gm = np.array([cl.get(int(e), int(e)) for e in m.index]); dd = m[C] - m[S]
    e2 = dict(n=len(m), mean_cal=float(m[C].mean()), mean_std=float(m[S].mean()), diff=float(dd.mean()),
              p=float(wilcoxon(m[C], m[S], alternative="greater", zero_method="zsplit").pvalue), wins=int((dd > 0).sum()), ties=int((dd == 0).sum()))
    e2["ci95_fire"], e2["ci95_cluster"] = boot(dd, gm, rng)
    e1["p_holm"], e2["p_holm"] = holm([e1["p"], e2["p"]])
    gc = growth_class(w["obs_growth_ha"][P].values); e3 = {}
    for k in ["all", "low", "mid", "high"]:
        sel = np.ones(len(w), bool) if k == "all" else gc == k
        x = w["burned_sorensen"][sel]; dd = x[C] - x[P]
        e3[k] = dict(n=int(sel.sum()), persistence=float(x[P].mean()), calibrated=float(x[C].mean()), standard=float(x[S].mean()),
                     diff_cal_minus_pers=float(dd.mean()), wins_cal=int((dd > 0).sum()))
    fa = w["false_alarm_ha"]
    e4 = dict(mean_cal=float(fa[C].mean()), mean_std=float(fa[S].mean()), median_cal=float(fa[C].median()), median_std=float(fa[S].median()),
              p=float(wilcoxon(fa[C], fa[S], alternative="less", zero_method="zsplit").pvalue))
    out.update(E1_growth_bias=e1, E2_growth_sorensen=e2, E3_vs_persistence=e3, E4_false_alarm=e4, growth_cuts_ha=GROWTH_CUTS_HA)
    json.dump(out, open(os.path.join(RES, f"endpoints_{which}.json"), "w"), indent=1)
    return out, w


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "training"
    out, w = main(which)
    if which == "training":
        q = np.quantile(w["obs_growth_ha"]["persistence"], [1 / 3, 2 / 3]).round(2)
        assert tuple(float(v) for v in q) == GROWTH_CUTS_HA, f"update GROWTH_CUTS_HA to {tuple(q)} before the freeze"
    print(json.dumps(out, indent=1))
