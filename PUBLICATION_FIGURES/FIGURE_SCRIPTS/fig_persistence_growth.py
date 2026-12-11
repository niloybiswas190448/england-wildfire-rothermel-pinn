"""Fig21 (manuscript Fig. 4): forecast growth bias and skill against no-growth persistence, training (LOFO) and frozen hold-out.
Data: 08_spread_model/results/holdout/calib_training.csv, holdout_metrics.csv (if present). Growth classes from a6_endpoints.GROWTH_CUTS_HA.
(A) growth bias ln((pred+1)/(obs+1)) per fire; (B) growth Sørensen; (C) burned Sørensen minus persistence by observed-growth class."""
import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pubstyle import fig, panel, export, save_data, INK, INK2, INK3, GRID, SM, DOUBLE, MODEL

RES = os.path.join(SM, "results", "holdout")
CUTS = (10.86, 73.65)                                   # = a6_endpoints.GROWTH_CUTS_HA (frozen)
M = [("standard_rothermel", "Standard Rothermel", MODEL["mtt_rothermel_SB"][1]),
     ("calibrated_rothermel", "Calibrated Rothermel", MODEL["mtt_rothermel_pinn_pooled_LOO"][1]),
     ("data_only", "Data-only network", MODEL["dataonly"][1])]
SETS = [("training", "calib_training.csv", "o", "Training 2012–24 (LOFO)"), ("hold-out", "holdout_metrics.csv", "D", "Hold-out 2025–26 (frozen)")]
rng = np.random.default_rng(20261211)


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return np.nan, np.nan
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


D = []
for s, f, _, _ in SETS:
    p = os.path.join(RES, f)
    if os.path.exists(p): D.append(pd.read_csv(p).assign(set=s))
d = pd.concat(D, ignore_index=True)
d["lgr"] = np.log((d.pred_growth_ha + 1) / (d.obs_growth_ha + 1))
og = d[d.model == "persistence"].set_index(["set", "event_id"]).obs_growth_ha
d["gclass"] = [("low" if g < CUTS[0] else "mid" if g < CUTS[1] else "high") for g in og.reindex(list(zip(d.set, d.event_id))).values]
sets = [s for s in SETS if (d.set == s[0]).any()]

f = fig(DOUBLE, DOUBLE * 0.40)
gs = f.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.42, left=0.07, right=0.99, bottom=0.2, top=0.9)
rows = []
for k, (col, lab, ylab) in enumerate([("lgr", "A", "Growth bias, ln[(pred + 1)/(obs + 1)]"), ("growth_sorensen", "B", "Growth Sørensen (new burn only)")]):
    ax = f.add_subplot(gs[k]); panel(ax, lab)
    for i, (m, name, c) in enumerate(M):
        for j, (s, _, mk, _) in enumerate(sets):
            x = d[(d.model == m) & (d.set == s)][col].dropna().values; xp = i + (j - (len(sets) - 1) / 2) * 0.32
            ax.scatter(xp + rng.uniform(-0.07, 0.07, len(x)), x, s=7, marker=mk, facecolor="white" if s == "hold-out" else c, edgecolor=c, lw=0.5, alpha=0.85, zorder=2)
            lo, hi = ci(x); ax.plot([xp - 0.11, xp + 0.11], [np.median(x)] * 2, color=INK, lw=1.2, zorder=3)
            rows.append({"panel": lab, "set": s, "model": m, "n": len(x), "median": float(np.median(x)), "mean": float(np.mean(x)), "mean_ci_lo": lo, "mean_ci_hi": hi})
    if col == "lgr":
        ax.axhline(0, color=INK2, lw=0.6, ls="--"); ax.text(2.45, 0.12, "unbiased", fontsize=5.8, color=INK2, ha="right", va="bottom")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Standard", "Calibrated", "Data-only"]); ax.set_ylabel(ylab); ax.set_xlim(-0.6, 2.6)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)

ax = f.add_subplot(gs[2]); panel(ax, "C")
cls = ["low", "mid", "high"]
for i, (m, name, c) in enumerate(M[:2]):
    for j, (s, _, mk, _) in enumerate(sets):
        for g_i, g in enumerate(cls):
            w = d[d.set == s].pivot_table(index=["event_id", "gclass"], columns="model", values="burned_sorensen").reset_index()
            x = (w[w.gclass == g][m] - w[w.gclass == g]["persistence"]).dropna().values
            if not len(x): continue
            xp = g_i + (i - 0.5) * 0.36 + (j - (len(sets) - 1) / 2) * 0.14; lo, hi = ci(x)
            ax.plot([xp, xp], [lo, hi], color=c, lw=0.9); ax.scatter([xp], [x.mean()], s=16, marker=mk, facecolor="white" if s == "hold-out" else c, edgecolor=c, lw=0.8, zorder=3)
            rows.append({"panel": "C", "set": s, "model": m, "class": g, "n": len(x), "mean": float(x.mean()), "mean_ci_lo": lo, "mean_ci_hi": hi, "wins": int((x > 0).sum())})
ax.axhline(0, color=INK2, lw=0.6, ls="--"); ax.text(-0.55, 0.01, "persistence", fontsize=5.8, color=INK2, ha="left", va="bottom")
n_tr = {g: int(((d.set == "training") & (d.model == "persistence") & (d.gclass == g)).sum()) for g in cls}
ax.set_xticks(range(3)); ax.set_xticklabels([f"Low growth\n< {CUTS[0]:g} ha", f"Mid\n{CUTS[0]:g}–{CUTS[1]:g} ha", f"High growth\n≥ {CUTS[1]:g} ha"])
ax.set_ylabel("Burned Sørensen minus persistence"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_xlim(-0.6, 2.6)
h = [plt.Line2D([], [], marker="s", ls="", color=c, ms=4, label=n) for _, n, c in M[:2]] + \
    [plt.Line2D([], [], marker=mk, ls="", mfc="white" if s == "hold-out" else INK3, mec=INK2, ms=4, label=l) for s, _, mk, l in sets]
f.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.0), fontsize=6.2, handletextpad=0.3, columnspacing=1.2)
save_data(pd.DataFrame(rows), "Fig21_persistence_growth")
print(export(f, "04_Model_Performance", "Fig21_persistence_growth"))
print(pd.DataFrame(rows).round(3).to_string())
