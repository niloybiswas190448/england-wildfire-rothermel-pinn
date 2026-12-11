"""A1: results tables for the spread paper (RQ1 forecast skill, RQ2 CFD vs uniform wind, RQ3 UK fuel factors).

Reads   08_spread_model/pinn_le/metrics.jsonl            main run (Living England fuels, CFD wind)
        08_spread_model/pinn_le_uniformwind/metrics.jsonl RQ2 ablation (same, uniform ERA5 wind), if present
        08_spread_model/pinn_le/pooled_parameters_all.json UK fuel adjustment factors (m5 --bootstrap)
Writes  08_spread_model/results/: table_skill.csv, table_paired.csv, table_wind_ablation.csv, table_fuel_factors.csv,
        results_summary.md
Statistics: unit = fire event. Mean with a 95 % event-bootstrap CI (2000 resamples, seed 0); paired differences with a
bootstrap CI, a two-sided Wilcoxon signed-rank p and the win count. Hold-out events are reported separately, never mixed.
Usage: python a1_results.py [--set train|holdout]
"""
import os, sys, json, argparse
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SM = os.path.join(os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "08_spread_model")
OUT = os.path.join(SM, "results"); os.makedirs(OUT, exist_ok=True)
MET = ["burned_sorensen", "hit_rate", "early_rate", "final_sorensen"]
NICE = {"mtt_rothermel_pinn_pooled_LOO": "PINN-calibrated Rothermel (pooled, leave-one-fire-out)",
        "mtt_rothermel_SB": "Standard Rothermel (Scott & Burgan)", "dataonly": "Data-only network (no physics)",
        "pinn_rothermel": "Rothermel-PINN (fitted to this fire)"}
PAIRS = [("forecast", "mtt_rothermel_pinn_pooled_LOO", "mtt_rothermel_SB"),          # RQ1, the central test
         ("forecast", "mtt_rothermel_pinn_pooled_LOO", "dataonly"),
         ("forecast", "mtt_rothermel_SB", "dataonly"),
         ("recon", "pinn_rothermel", "mtt_rothermel_SB"),
         ("recon", "pinn_rothermel", "dataonly")]
rng = np.random.default_rng(0)


def boot_ci(x, B=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3: return np.nan, np.nan
    b = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return np.percentile(b, 2.5), np.percentile(b, 97.5)


def load(d):
    f = os.path.join(SM, d, "metrics.jsonl")
    if not os.path.exists(f): return None
    m = pd.read_json(f, lines=True)
    if "seed" in m: m = m[m.seed.fillna(0) == 0]
    return m.drop_duplicates(["event_id", "task", "model"], keep="last")


def paired(m, task, a, b, metric="burned_sorensen"):
    w = m[m.task == task].pivot(index="event_id", columns="model", values=metric)
    if a not in w or b not in w: return None
    d = (w[a] - w[b]).dropna()
    if len(d) < 3: return None
    lo, hi = boot_ci(d)
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return {"task": task, "model": a, "vs": b, "metric": metric, "n": len(d), "mean_a": w.loc[d.index, a].mean(),
            "mean_b": w.loc[d.index, b].mean(), "diff": d.mean(), "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p,
            "wins": int((d > 0).sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="train", choices=["train", "holdout"]); a = ap.parse_args()
    ev = pd.read_csv(os.path.join(SM, "events", "events_spread.csv")).set_index("event_id")
    keep = lambda m: m[m.event_id.map(ev.holdout) == (a.set == "holdout")].assign(zone=lambda x: x.event_id.map(ev.zone))
    main = keep(load("pinn_le")); abl = load("pinn_le_uniformwind"); abl = keep(abl) if abl is not None else None
    tag = "" if a.set == "train" else "_holdout"

    # ---- skill table (RQ1)
    rows = []
    for (task, model), g in main.groupby(["task", "model"]):
        r = {"task": task, "model": model, "n_events": len(g)}
        for k in MET:
            if k in g and g[k].notna().any():
                r[k] = g[k].mean(); r[k + "_ci"] = "[%.2f, %.2f]" % boot_ci(g[k])
        r["false_alarm_ha_median"] = g.false_alarm_ha.median()
        rows.append(r)
    skill = pd.DataFrame(rows); skill.to_csv(os.path.join(OUT, f"table_skill{tag}.csv"), index=False)

    # ---- paired tests, all events and by zone
    pr = []
    for task, x, y in PAIRS:
        for zone, g in [("all", main)] + list(main.groupby("zone")):
            for met in ("burned_sorensen", "false_alarm_ha"):
                r = paired(g, task, x, y, met)
                if r: pr.append({**r, "zone": zone})
    pr = pd.DataFrame(pr); pr.to_csv(os.path.join(OUT, f"table_paired{tag}.csv"), index=False)

    # ---- RQ2: CFD minus uniform wind, same model, same fire
    wa = pd.DataFrame()
    if abl is not None and len(abl):
        both = pd.concat([main.assign(model=main.model + "|cfd"), abl.assign(model=abl.model + "|uniform")])
        out = []
        for (task, model) in set(zip(abl.task, abl.model)):
            for zone, g in [("all", both)] + list(both.groupby("zone")):
                r = paired(g, task, model + "|cfd", model + "|uniform")
                if r: out.append({**r, "zone": zone})
        wa = pd.DataFrame(out); wa.to_csv(os.path.join(OUT, f"table_wind_ablation{tag}.csv"), index=False)

    # ---- RQ3: UK fuel adjustment factors
    ff = pd.DataFrame()
    pf = os.path.join(SM, "pinn_le", "pooled_parameters_all.json")
    if os.path.exists(pf):
        P = json.load(open(pf)); ci = P.get("ci95", {}); bh = P.get("burned_ha_by_fuel", {})
        ff = pd.DataFrame([{"fuel": k, "SB_model": None, "adjustment": v, "ci_lo": ci.get("adj", {}).get(k, [np.nan] * 2)[0],
                            "ci_hi": ci.get("adj", {}).get(k, [np.nan] * 2)[1], "burned_ha": bh.get(k)} for k, v in P["pooled"]["adj"].items()])
        from spread_common import FUEL_SCHEMES
        inv = {v: k for k, v in FUEL_SCHEMES["le"]["names"].items()}
        ff["SB_model"] = ff.fuel.map(lambda f: FUEL_SCHEMES["le"]["fm"].get(inv.get(f)))
        ff = pd.concat([ff, pd.DataFrame([{"fuel": f"wind multiplier c_w", "adjustment": P["pooled"]["c_w"], "ci_lo": ci.get("c_w", [np.nan])[0], "ci_hi": ci.get("c_w", [np.nan, np.nan])[1]},
                                          {"fuel": f"slope multiplier c_s", "adjustment": P["pooled"]["c_s"], "ci_lo": ci.get("c_s", [np.nan])[0], "ci_hi": ci.get("c_s", [np.nan, np.nan])[1]}])])
        ff.to_csv(os.path.join(OUT, "table_fuel_factors.csv"), index=False)

    # ---- markdown summary
    f2 = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
    L = [f"# Spread paper results ({a.set} events; Living England fuels; unit = fire event)", ""]
    L += ["## Skill (mean, 95 % event-bootstrap CI)", "", "| Task | Model | n | Burned Sørensen | Hit rate | Early rate | False alarm, median ha |", "|---|---|---|---|---|---|---|"]
    for r in skill.sort_values(["task", "model"]).itertuples():
        g = r._asdict()
        L.append(f"| {r.task} | {NICE.get(r.model, r.model)} | {r.n_events} | {f2(g.get('burned_sorensen'))} {g.get('burned_sorensen_ci', '')} | "
                 f"{f2(g.get('hit_rate'))} | {f2(g.get('early_rate'))} | {r.false_alarm_ha_median:.0f} |")
    L += ["", "## Paired comparisons (A minus B, burned Sørensen)", "", "| Task | A | B | Zone | n | Diff [95 % CI] | Wilcoxon p | A wins |", "|---|---|---|---|---|---|---|---|"]
    for r in pr[pr.metric == "burned_sorensen"].itertuples():
        L.append(f"| {r.task} | {r.model} | {r.vs} | {r.zone} | {r.n} | {r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.wilcoxon_p:.3g} | {r.wins}/{r.n} |")
    if len(wa):
        L += ["", "## RQ2: CFD terrain wind minus uniform ERA5 wind (burned Sørensen)", "", "| Task | Model | Zone | n | Diff [95 % CI] | Wilcoxon p | CFD wins |", "|---|---|---|---|---|---|---|"]
        for r in wa.sort_values(["task", "model", "zone"]).itertuples():
            L.append(f"| {r.task} | {r.model.split('|')[0]} | {r.zone} | {r.n} | {r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.wilcoxon_p:.3g} | {r.wins}/{r.n} |")
    if len(ff):
        L += ["", "## RQ3: UK rate-of-spread adjustment factors (× Scott & Burgan model; 95 % bootstrap CI)", "", "| Fuel | S&B model | Factor | 95 % CI | Burned ha |", "|---|---|---|---|---|"]
        for r in ff.itertuples():
            L.append(f"| {r.fuel} | {r.SB_model or ''} | {r.adjustment:.2f} | [{f2(r.ci_lo)}, {f2(r.ci_hi)}] | {'' if pd.isna(r.burned_ha) else f'{r.burned_ha:.0f}'} |")
    open(os.path.join(OUT, f"results_summary{tag}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
