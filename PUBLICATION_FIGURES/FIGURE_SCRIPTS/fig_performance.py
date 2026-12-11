"""Fig 10 performance dashboard (raincloud: half-violin + box + fires + paired lines; mean with 95 % event-bootstrap CI;
paired Wilcoxon with Benjamini-Hochberg across the comparisons shown) and Fig 11 predicted vs observed burned area
(1:1, factor-2 band, Bland-Altman on log10 area with bootstrap CI of the bias and 95 % limits of agreement).
Unit = fire. Models are compared only on fires where all compared models have a value (paired design).
"""
import os, json
import numpy as np, pandas as pd, pyogrio
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, wilcoxon
import pubstyle as ps

rng = np.random.default_rng(20261209)
TASKS = {"recon": ["pinn_rothermel", "mtt_rothermel_SB", "dataonly"],
         "forecast": ["mtt_rothermel_pinn_pooled_LOO", "mtt_rothermel_SB", "dataonly"]}
TLAB = {"recon": "Reconstruction (every 4th overpass withheld)", "forecast": "Forecast (seed ≤ 24 h, scored 24–72 h)"}
SHORT = {"pinn_rothermel": "Rothermel-\nPINN", "mtt_rothermel_pinn_pooled_LOO": "PINN-\ncalibrated", "mtt_rothermel_SB": "Standard\nRothermel",
         "dataonly": "Data-only\nnetwork"}
FLOOR = 0.09   # ha: one 30 m cell; zero false-alarm area is drawn at this floor and labelled 0
METRICS = [("burned_sorensen", "Burned-area Sørensen (↑)", False), ("hit_rate", "Hit rate of withheld detections (↑)", False),
           ("false_alarm_ha", "False-alarm area, ha (↓, log)", True)]


def load():
    ev = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id")
    m = pd.read_json(os.path.join(ps.SM, "pinn_le", "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d); note = ""
    if not (m.model == "mtt_rothermel_pinn_pooled_LOO").any():
        fi = os.path.join(ps.SM, "pinn_le", "metrics_interim.jsonl")
        if os.path.exists(fi): m = pd.concat([m, pd.read_json(fi, lines=True).assign(task="forecast")]); note = "pooled forecast from the interim run"
    m = m.drop_duplicates(["event_id", "task", "model"], keep="last")
    m = m[~m.event_id.map(ev.holdout).fillna(True).astype(bool)]
    n_tr = m[(m.task == "recon") & (m.model == "pinn_rothermel")].event_id.nunique()
    if n_tr < 43: note = f"training batch not complete ({n_tr} of 43 fires)" + (f"; {note}" if note else "")
    return m, ev, note


def boot_mean(v, B=4000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3: return np.nan, np.nan, np.nan
    b = v[rng.integers(0, len(v), (B, len(v)))].mean(1); return v.mean(), *np.percentile(b, [2.5, 97.5])


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); r = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(p); q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1); return q


def raincloud(ax, W, models, logy):
    """W: fires x models (complete cases). Paired lines, half-violins, boxes, points, mean +- CI."""
    X = np.arange(len(models))
    tr = (lambda v: np.log10(np.maximum(v, FLOOR))) if logy else (lambda v: v)
    Y = tr(W[models].values)
    for row in Y: ax.plot(X + 0.12, row, color="#d6d6d6", lw=0.4, zorder=1)
    for k, mdl in enumerate(models):
        c = ps.MODEL[mdl][1]; v = Y[:, k]
        if np.ptp(v) > 0:
            g = np.linspace(v.min(), v.max(), 120); d = gaussian_kde(v)(g); d = d / d.max() * 0.34
            ax.fill_betweenx(g, k - 0.06 - d, k - 0.06, color=c, alpha=0.35, lw=0)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((k - 0.05, q1), 0.06, q3 - q1, fc="white", ec=c, lw=0.8, zorder=3)); ax.plot([k - 0.05, k + 0.01], [q2, q2], color=c, lw=1.1, zorder=4)
        ax.scatter(k + 0.12 + rng.uniform(-0.035, 0.035, len(v)), v, s=6, color=c, lw=0, alpha=0.85, zorder=2)
        mu, lo, hi = boot_mean(W[mdl].values)
        if logy: mu, lo, hi = np.log10(max(mu, FLOOR)), np.log10(max(lo, FLOOR)), np.log10(max(hi, FLOOR))
        ax.errorbar(k + 0.3, mu, yerr=[[mu - lo], [hi - mu]], fmt="D", ms=3.2, color=ps.INK, mfc=c, mec=ps.INK, mew=0.5, elinewidth=0.9, capsize=0, zorder=5)
    ax.set_xticks(X); ax.set_xticklabels([SHORT[mdl] for mdl in models], fontsize=5.8)
    ax.set_xlim(-0.55, len(models) - 0.45)
    if logy:
        t = [v for v in [1, 10, 100, 1000, 10000] if np.log10(v) <= Y.max() + 0.3]
        ax.set_yticks([np.log10(FLOOR)] + list(np.log10(t))); ax.set_yticklabels(["0"] + [f"{v:,}" for v in t])


def fig10(m, note):
    f, axs = plt.subplots(2, 3, figsize=(ps.DOUBLE, ps.DOUBLE * 0.74)); tests = []
    for r, (task, models) in enumerate(TASKS.items()):
        for c, (met, lab, logy) in enumerate(METRICS):
            ax = axs[r, c]
            W = m[(m.task == task) & m.model.isin(models)].pivot(index="event_id", columns="model", values=met)
            W = W.reindex(columns=models).dropna()
            if len(W) < 3: ax.axis("off"); continue
            raincloud(ax, W, models, logy); ax.set_ylabel(lab, fontsize=6.3)
            if met == "burned_sorensen" or met == "hit_rate": ax.set_ylim(-0.03, 1.32); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_title(f"n = {len(W)} fires (complete cases)", fontsize=5.6, loc="left", color=ps.INK2, pad=10)
            ref = models[0]
            for k, other in enumerate(models[1:], start=1):
                d = W[ref] - W[other]; mu, lo, hi = boot_mean(d.values)
                p = wilcoxon(W[ref], W[other]).pvalue if (d != 0).sum() >= 5 else np.nan
                tests.append({"task": task, "metric": met, "model": ref, "vs": other, "n": len(W), "mean_diff": mu, "ci_lo": lo, "ci_hi": hi,
                              "wilcoxon_p": p, "wins": int((d > 0).sum() if not logy else (d < 0).sum()), "ax": (r, c), "k": k})
            ps.panel(ax, "ABCDEF"[r * 3 + c], x=-0.2, y=1.06)
        axs[r, 0].annotate(TLAB[task], xy=(-0.33, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=6.8, fontweight="bold")
    T = pd.DataFrame(tests); T["q_bh"] = bh(T.wilcoxon_p.fillna(1).values)
    for t in T.itertuples():
        ax = axs[t.ax]; y0, y1 = ax.get_ylim(); top = (1.04 if t.metric != "false_alarm_ha" else y1 + 0.05 * (y1 - y0)); h = 0.085 * (y1 - y0)
        yb = top + (t.k - 1) * h; col = ps.INK if t.q_bh < 0.05 else ps.INK3
        ax.plot([0, 0, t.k, t.k], [yb - 0.02 * (y1 - y0), yb, yb, yb - 0.02 * (y1 - y0)], color=col, lw=0.5, clip_on=False)
        dtxt = (f"{t.mean_diff:+.2f}" if abs(t.mean_diff) < 10 else f"{t.mean_diff:+.0f} ha").replace("-", "−")
        ax.text(t.k / 2, yb + 0.006 * (y1 - y0), f"Δ {dtxt}, q = {t.q_bh:.2g}", ha="center", va="bottom", fontsize=5.0, color=col, clip_on=False)
        if t.metric == "false_alarm_ha": ax.set_ylim(y0, max(y1, yb + h))
    if note: f.text(0.99, 0.997, "INTERIM: " + note, ha="right", va="top", fontsize=5.6, color="#b03a2e")
    f.text(0.01, 0.003, "Diamond: mean with 95 % event-bootstrap CI. Δ: paired mean difference (first model minus comparator); q: Wilcoxon signed-rank, BH-adjusted over all comparisons shown.",
           fontsize=5.3, color=ps.INK2)
    f.tight_layout(rect=(0.03, 0.02, 1, 1), h_pad=1.6, w_pad=1.2)
    return f, T.drop(columns=["ax", "k"])


def fig11(m, ev, note):
    per = pyogrio.read_dataframe(os.path.join(ps.SM, "events", "observations.gpkg"), layer="perimeters", read_geometry=False).set_index("event_id")
    f, axs = plt.subplots(2, 2, figsize=(ps.DOUBLE, ps.DOUBLE * 0.80)); rows = []
    for c, (task, models) in enumerate(TASKS.items()):
        W = m[(m.task == task) & m.model.isin(models)].pivot(index="event_id", columns="model", values="burned_area_end_ha").reindex(columns=models)
        W = W[W.index.isin(per.index)].dropna()
        obs = per.area_ha.reindex(W.index); hull = ev.hull_area_ha.reindex(W.index)
        ax = axs[0, c]; hi = max(W.values.max(), obs.max(), hull.max()) * 1.6
        lo = min(W.values.clip(min=0.09).min(), obs.min()) * 0.6
        ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color="#efefef", lw=0, zorder=0); ax.plot([lo, hi], [lo, hi], color=ps.INK3, lw=0.7, zorder=1)
        for i in W.index: ax.plot([obs[i], hull[i]], [W.loc[i].min()] * 2, color="#d0d0d0", lw=0.5, zorder=1)
        for k, mdl in enumerate(models):
            ax.scatter(obs, W[mdl].clip(lower=0.09), s=12, marker="osD"[k], color=ps.MODEL[mdl][1], edgecolor="white", linewidth=0.3, zorder=3 + k, label=ps.MODEL[mdl][0])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
        fmt = plt.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"); ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
        ax.set_xlabel("Observed burned area, independent perimeter (ha)"); ax.set_ylabel("Predicted burned area at fire end (ha)")
        ax.set_title(f"{TLAB[task]}; n = {len(W)} fires", fontsize=5.8, loc="left", color=ps.INK2); ax.legend(fontsize=5.3, loc="lower right", frameon=False)
        ps.panel(ax, "AB"[c], x=-0.16, y=1.06)
        # Bland-Altman on log10
        ax = axs[1, c]; ext = []
        for k, mdl in enumerate(models):
            a, b = np.log10(W[mdl].clip(lower=0.09)), np.log10(obs); mean, diff = (a + b) / 2, a - b
            bias = diff.mean(); sd = diff.std(ddof=1); bb = np.array([diff.values[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)])
            col = ps.MODEL[mdl][1]
            ax.scatter(mean, diff, s=11, marker="osD"[k], color=col, edgecolor="white", linewidth=0.3, zorder=3)
            ax.axhline(bias, color=col, lw=1.0); ax.axhspan(*np.percentile(bb, [2.5, 97.5]), color=col, alpha=0.08, lw=0)
            for L in (bias - 1.96 * sd, bias + 1.96 * sd): ax.axhline(L, color=col, lw=0.6, ls=(0, (3, 2)))
            ext += [diff.min(), diff.max(), bias - 1.96 * sd, bias + 1.96 * sd]
            rows.append({"task": task, "model": mdl, "n": len(diff), "bias_log10": bias, "bias_ci_lo": np.percentile(bb, 2.5), "bias_ci_hi": np.percentile(bb, 97.5),
                         "loa_lo": bias - 1.96 * sd, "loa_hi": bias + 1.96 * sd, "ratio_geo_mean": 10 ** bias})
        ax.axhline(0, color=ps.INK3, lw=0.5)
        ax.set_xlabel("Geometric mean of predicted and observed area (ha)"); ax.set_ylabel("Predicted / observed area (log scale)")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{10 ** v:,.0f}"))
        y0, y1 = min(min(ext), 0) - 0.15, max(ext) + 0.15; ax.set_ylim(y0, y1)
        yv = [r for r in [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300] if y0 <= np.log10(r) <= y1]
        ax.set_yticks(np.log10(yv)); ax.set_yticklabels([f"×{r:g}" for r in yv])
        x0, x1 = ax.get_xlim(); xv = [r for r in [10, 20, 50, 100, 200, 500, 1000, 2000, 5000] if x0 <= np.log10(r) <= x1]
        ax.set_xticks(np.log10(xv)); ax.set_xlim(x0, x1)
        ps.panel(ax, "CD"[c], x=-0.16, y=1.06)
    f.text(0.01, 0.003, "Grey band: within a factor of 2. Grey segment: observed-area range from the perimeter to the VIIRS envelope (observation uncertainty).\n"
                        "C–D: Bland–Altman on log area; solid = mean bias (shaded: 95 % bootstrap CI), dashed = 95 % limits of agreement.", fontsize=5.3, color=ps.INK2)
    if note: f.text(0.99, 0.985, "INTERIM: " + note, ha="right", va="top", fontsize=5.6, color="#b03a2e")
    f.tight_layout(rect=(0, 0.02, 1, 0.98), h_pad=1.8)
    return f, pd.DataFrame(rows)


if __name__ == "__main__":
    m, ev, note = load()
    f, T = fig10(m, note); ps.export(f, "04_Model_Performance", "Fig10_performance_dashboard"); ps.save_data(T, "fig10_paired_tests")
    ps.save_data(m[["event_id", "task", "model", "burned_sorensen", "hit_rate", "early_rate", "false_alarm_ha", "final_sorensen", "burned_area_end_ha"]], "fig10_metrics_by_fire")
    ps.log("Fig10_performance_dashboard", {"interim": bool(note), "note": note, "tests": len(T)})
    f, BA = fig11(m, ev, note); ps.export(f, "04_Model_Performance", "Fig11_observed_vs_predicted"); ps.save_data(BA, "fig11_bland_altman")
    ps.log("Fig11_observed_vs_predicted", {"interim": bool(note), "note": note})
    print(T.round(3).to_string()); print(BA.round(3).to_string())
