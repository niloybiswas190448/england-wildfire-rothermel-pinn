"""A3: robustness of the conclusions (paper section 3.5; Table 5).

R1 seeds  - PINN reconstruction on the A+ training fires with seeds 0, 1, 2: spread of skill and of the learned factors.
S1/S2     - alternative Scott & Burgan mapping (le_alt) and fully cured grass (cured): does the PINN-calibrated forecast
            still beat standard Rothermel, and is the calibrated rate of spread (factor x Rothermel R0) stable even though
            the base model changed? (If the PINN absorbs the mapping choice, the calibrated ROS should move much less than R0.)
Writes 08_spread_model/results/table_robustness_seeds.csv, table_sensitivity.csv, robustness_summary.md
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import rothermel as ro
from spread_common import FUEL_SCHEMES
from m4_mtt_baseline import LIVE_HERB

SM = os.path.join(os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "08_spread_model")
OUT = os.path.join(SM, "results")
RUNS = {"main": ("pinn_le", "le", "schedule"), "S1 mapping (heather SH5, grass GR4)": ("pinn_le_alt", "le_alt", "schedule"),
        "S2 grass fully cured": ("pinn_le_cured", "le", "cured")}
FUELS = ["semi-natural grassland", "heather (dwarf shrub heath)", "bog", "bracken"]
rng = np.random.default_rng(0)


def load(d):
    f = os.path.join(SM, d, "metrics.jsonl")
    return pd.read_json(f, lines=True) if os.path.exists(f) else None


def boot(x, B=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3: return np.nan, np.nan
    b = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return np.percentile(b, 2.5), np.percentile(b, 97.5)


def r0_mmin(scheme, curing, fuel, m=8.0, month=7):
    k = {v: k for k, v in FUEL_SCHEMES[scheme]["names"].items()}[fuel]
    R0, _ = ro.no_wind_no_slope(FUEL_SCHEMES[scheme]["fm"][k], np.array([m]), live_herb=30.0 if curing == "cured" else LIVE_HERB[month], live_woody=90.0)
    return float(np.atleast_1d(R0)[0]) * 0.3048


if __name__ == "__main__":
    ev = pd.read_csv(os.path.join(SM, "events", "events_spread.csv")).set_index("event_id")
    cov = pd.read_csv(os.path.join(OUT, "event_covariates.csv")).set_index("event_id")
    L = ["# Robustness (training fires)", ""]

    # ---- R1 seeds
    m = load("pinn_le")
    s = m[(m.task == "recon") & (m.model == "pinn_rothermel")].drop_duplicates(["event_id", "seed"], keep="last")
    s = s[s.event_id.isin(s[s.seed > 0].event_id)]
    rows = []
    for eid, g in s.groupby("event_id"):
        if g.seed.nunique() < 2: continue
        P = [json.loads(p) for p in g.params]
        r = {"event_id": eid, "n_seeds": g.seed.nunique(), "sorensen_mean": g.burned_sorensen.mean(), "sorensen_sd": g.burned_sorensen.std(),
             "c_w_cv": np.std([p["c_w"] for p in P]) / np.mean([p["c_w"] for p in P])}
        for f in FUELS:
            share = cov.loc[eid, "share_" + f.split(" (")[0].replace(" ", "_").replace("/", "_").replace("heather", "heather")] if eid in cov.index else 0
            v = np.array([p["adj"][f] for p in P])
            r[f"cv_{f.split(' (')[0]}"] = v.std() / v.mean() if share >= 0.10 else np.nan
        rows.append(r)
    R1 = pd.DataFrame(rows); R1.to_csv(os.path.join(OUT, "table_robustness_seeds.csv"), index=False)
    if len(R1):
        L += [f"## R1 seeds (A+ fires, n = {len(R1)}, 3 seeds each)", "",
              f"- Reconstruction Sørensen, SD across seeds: median {R1.sorensen_sd.median():.3f}, max {R1.sorensen_sd.max():.3f}",
              *[f"- {c[3:]} factor, CV across seeds (fires where it covers ≥ 10 %): median {R1[c].median():.1%}, max {R1[c].max():.1%}"
                for c in R1 if c.startswith("cv_") and R1[c].notna().any()],
              f"- wind multiplier c_w, CV across seeds: median {R1.c_w_cv.median():.1%}", ""]

    # ---- S1/S2
    rows = []
    for name, (d, scheme, curing) in RUNS.items():
        m = load(d)
        if m is None: continue
        m = m[m.seed.fillna(0) == 0] if "seed" in m else m
        m = m[~m.event_id.map(ev.holdout).fillna(True).astype(bool)].drop_duplicates(["event_id", "task", "model"], keep="last")
        w = m[m.task == "forecast"].pivot(index="event_id", columns="model", values="burned_sorensen")
        r = {"run": name}
        if {"mtt_rothermel_pinn_pooled_LOO", "mtt_rothermel_SB"} <= set(w):
            dd = (w.mtt_rothermel_pinn_pooled_LOO - w.mtt_rothermel_SB).dropna(); lo, hi = boot(dd)
            r.update({"n": len(dd), "forecast_pooled": w.mtt_rothermel_pinn_pooled_LOO.mean(), "forecast_SB": w.mtt_rothermel_SB.mean(),
                      "diff": dd.mean(), "ci_lo": lo, "ci_hi": hi, "wins": int((dd > 0).sum())})
        pf = os.path.join(SM, d, "pooled_parameters_all.json")
        if os.path.exists(pf):
            P = json.load(open(pf))["pooled"]
            for f in FUELS:
                r0 = r0_mmin(scheme, curing, f); short = f.split(" (")[0]
                r[f"R0_{short}"] = r0; r[f"factor_{short}"] = P["adj"][f]; r[f"calROS_{short}"] = r0 * P["adj"][f]
            r["c_w"] = P["c_w"]
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "table_sensitivity.csv"), index=False)
    if len(S):
        L += ["## S1/S2: do the conclusions survive other modelling choices?", "",
              "| Run | n | PINN-calibrated forecast | Standard Rothermel | Difference [95 % CI] | Wins |", "|---|---|---|---|---|---|"]
        for r in S.itertuples():
            g = r._asdict()
            if pd.notna(g.get("diff", np.nan)):
                L.append(f"| {r.run} | {r.n:.0f} | {r.forecast_pooled:.2f} | {r.forecast_SB:.2f} | {r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.wins:.0f}/{r.n:.0f} |")
        L += ["", "Calibrated no-wind, no-slope rate of spread at 8 % fuel moisture in July (m/min) = factor × Rothermel R0:", "",
              "| Fuel | " + " | ".join(S.run) + " | Spread of R0 | Spread of calibrated ROS |", "|---|" + "---|" * (len(S) + 2)]
        for f in FUELS:
            short = f.split(" (")[0]
            if f"calROS_{short}" not in S: continue
            r0, cr = S[f"R0_{short}"], S[f"calROS_{short}"]
            L.append(f"| {short} | " + " | ".join(f"{a:.2f} (R0 {b:.2f})" for a, b in zip(cr, r0)) +
                     f" | ×{r0.max() / r0.min():.1f} | ×{cr.max() / cr.min():.1f} |")
    open(os.path.join(OUT, "robustness_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
