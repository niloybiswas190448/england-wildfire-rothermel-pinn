"""Spatial CV (Figs 12-14), sensitivity (15-16), uncertainty (17) and residual spatial autocorrelation (Fig S1).
Inputs: 08_spread_model/results/generalisation/* written by scripts/spread/a4_generalisation.py (cv, sens, unc, sobol).
Unit of analysis = fire. Moran's I is computed on per-fire residuals with inverse-distance and distance-band weights
(permutation p, 999 draws), never on pixels.
Usage: python fig_generalisation.py [12 13 14 15 16 17 S1]
"""
import os, sys, json
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy.stats import wilcoxon
from types import SimpleNamespace
import pubstyle as ps

GEN = os.path.join(ps.SM, "results", "generalisation"); rng = np.random.default_rng(20261209)
EV = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id")
EV["x"] = (EV.dom_x0 + EV.dom_x1) / 2; EV["y"] = (EV.dom_y0 + EV.dom_y1) / 2
UK = gpd.read_file(os.path.join(ps.ROOT, "00_boundaries", "Countries_December_2024_Boundaries_UK_BGC.gpkg")).to_crs(27700)
ENGL = UK[UK[[c for c in UK.columns if c.upper().startswith("CTRY") and c.upper().endswith("NM")][0]] == "England"]
ORDER = ["insample", "lofo", "buffer25", "buffer50", "buffer100", "block5", "lozo", "temporal"]
SLAB = {"insample": "In-sample\n(reference)", "lofo": "Leave-one-\nfire-out", "buffer25": "LOFO +\n25 km buffer", "buffer50": "LOFO +\n50 km buffer",
        "buffer100": "LOFO +\n100 km buffer", "block5": "Spatial\nblocks (k = 5)", "lozo": "Leave-one-\nzone-out", "temporal": "Temporal\nhold-out"}
one = lambda s: SLAB[s].replace("-\n", "-").replace("\n", " ")
SHORT = {"insample": "In-\nsample", "lofo": "LOFO", "buffer25": "LOFO\n+25 km", "buffer50": "LOFO\n+50 km", "buffer100": "LOFO\n+100 km",
         "block5": "Blocks\n(k = 5)", "lozo": "Leave-\nzone-out", "temporal": "Temporal", "SB": "Standard\nRothermel"}
short1 = lambda s: SHORT[s].replace("-\n", "-").replace("\n", " ").replace("+", "+ ")
qtxt = lambda v: "q < 0.001" if v < 0.001 else f"q = {v:.2g}"
POOL, EXCL, TGT = "#2f7466", "#cfcfcf", ps.INK


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); r = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(p); q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1); return q


def boot(v, B=4000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; b = v[np.random.default_rng(20261211).integers(0, len(v), (B, len(v)))].mean(1)   # own seed
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def load_cv():
    cv = pd.read_json(os.path.join(GEN, "cv_metrics.jsonl"), lines=True).drop_duplicates(["event_id", "strategy"], keep="last")
    m = pd.read_json(os.path.join(ps.SM, "pinn_le", "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d).drop_duplicates(["event_id", "task", "model"], keep="last")
    sb = m[(m.task == "forecast") & (m.model == "mtt_rothermel_SB")].set_index("event_id").burned_sorensen
    W = cv.pivot(index="event_id", columns="strategy", values="burned_sorensen"); W["SB"] = sb.reindex(W.index)
    return cv, W


# ------------------------------------------------------------------------------------------------ Fig 12 design
def fig12(cv):
    blk = {int(k): v for k, v in json.load(open(os.path.join(GEN, "cv_blocks_kmeans5.json"))).items()}
    tr = sorted(blk); D = lambda a, b: np.hypot(EV.x[a] - EV.x[b], EV.y[a] - EV.y[b]) / 1000
    t = max(tr, key=lambda i: sum(D(i, j) < 50 for j in tr))                       # target with the most neighbours < 50 km
    ho = [int(i) for i in EV.index[EV.holdout & EV.tier.isin(["A", "A+"])]]
    S = {"insample": tr, "lofo": [i for i in tr if i != t], "buffer50": [i for i in tr if i != t and D(i, t) > 50],
         "buffer100": [i for i in tr if i != t and D(i, t) > 100], "block5": [i for i in tr if blk[i] != blk[t]],
         "lozo": [i for i in tr if EV.zone[i] != EV.zone[t]], "temporal": tr}
    f, axs = plt.subplots(2, 4, figsize=(ps.DOUBLE, ps.DOUBLE * 0.62), gridspec_kw=dict(wspace=0.02, hspace=0.16, left=0.01, right=0.99, top=0.93, bottom=0.02))
    x0, y0, x1, y1 = ENGL.total_bounds
    for k, (s, pool) in enumerate(S.items()):
        ax = axs.ravel()[k]; ENGL.plot(ax=ax, color="#f3f3f1", ec=ps.AXIS, lw=0.3)
        tg = ho if s == "temporal" else [t]
        ex = [i for i in tr if i not in pool and i not in tg]
        ax.scatter(EV.x[ex], EV.y[ex], s=9, facecolor="white", edgecolor="#9a9a9a", lw=0.5, zorder=3)
        ax.scatter(EV.x[pool], EV.y[pool], s=9, color=POOL, lw=0, zorder=4)
        ax.scatter(EV.x[tg], EV.y[tg], s=28 if s != "temporal" else 14, marker="*", color=TGT, lw=0, zorder=5)
        if s.startswith("buffer"): ax.add_patch(Circle((EV.x[t], EV.y[t]), float(s[6:]) * 1000, fill=False, ec=ps.INK, lw=0.6, ls=(0, (2, 1.5))))
        if s == "block5":
            for b in set(blk.values()):
                pts = np.array([[EV.x[i], EV.y[i]] for i in tr if blk[i] == b])
                if len(pts) >= 3:
                    from scipy.spatial import ConvexHull
                    h = ConvexHull(pts); ax.fill(*pts[h.vertices].T, fc="none", ec=ps.INK3, lw=0.5, ls=(0, (1, 1)))
        ax.set_xlim(x0 - 2e4, x1 + 2e4); ax.set_ylim(y0 - 2e4, y1 + 2e4); ps.clean_map(ax)
        ax.set_title(one(s) + f"\npooled: {len(pool)} · target{'s' if len(tg) > 1 else ''}: {len(tg)}", fontsize=5.8, pad=2)
        ps.panel(ax, "ABCDEFG"[k], x=0.02, y=0.93)
    ax = axs.ravel()[7]; ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker="*", ls="", color=TGT, ms=7, label="Target fire(s) forecast"),
                       Line2D([], [], marker="o", ls="", color=POOL, ms=4, label="Fires whose PINN parameters\nare pooled"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="#9a9a9a", ms=4, label="Training fires excluded"),
                       Line2D([], [], color=ps.INK, lw=0.6, ls=(0, (2, 1.5)), label="Exclusion buffer"),
                       Line2D([], [], color=ps.INK3, lw=0.6, ls=(0, (1, 1)), label="k-means spatial block")],
              loc="center left", fontsize=5.8, frameon=False, labelspacing=1.0)
    ax.text(0.0, 0.05, f"Example target: fire {t} ({EV.zone[t]}).\nIn-sample pools the target itself (leak).\nTemporal: 2012–24 → 2025–26, run once.",
            transform=ax.transAxes, fontsize=5.5, color=ps.INK2)
    return f, t


# ------------------------------------------------------------------------------------------------ Fig 13 performance by strategy
def fig13(cv, W):
    cols = [s for s in ORDER if s in W.columns] + ["SB"]
    C = W[cols].dropna(subset=[c for c in cols if c != "temporal"]); X = np.arange(len(cols))
    f, (a, b) = plt.subplots(1, 2, figsize=(ps.DOUBLE, ps.DOUBLE * 0.40), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.42))
    for _, row in C.iterrows(): a.plot(X[:-1], row[cols[:-1]].values, color="#dedede", lw=0.35, zorder=1)
    for k, s in enumerate(cols):
        v = C[s].dropna().values; col = ps.MODEL["mtt_rothermel_SB"][1] if s == "SB" else (ps.INK3 if s == "insample" else ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1])
        a.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=5, color=col, alpha=0.7, lw=0, zorder=2)
        mu, lo, hi = boot(v); a.errorbar(k + 0.25, mu, yerr=[[mu - lo], [hi - mu]], fmt="D", ms=3.5, mfc=col, mec=ps.INK, mew=0.5, color=ps.INK, elinewidth=0.9, zorder=4)
    a.set_xticks(X); a.set_xticklabels([SHORT[s] for s in cols], fontsize=5.6); a.set_ylabel("Forecast burned-area Sørensen")
    a.set_ylim(0, 1.02); a.set_title(f"n = {len(C)} training fires (paired)", fontsize=5.8, loc="left", color=ps.INK2); ps.panel(a, "A", x=-0.08)
    rows = []
    for s in [c for c in cols if c not in ("SB", "temporal")]:
        d = (C[s] - C["SB"]).dropna(); mu, lo, hi = boot(d.values); p = wilcoxon(d).pvalue if (d != 0).sum() >= 5 else np.nan
        rows.append({"strategy": s, "n": len(d), "gain_vs_SB": mu, "ci_lo": lo, "ci_hi": hi, "wins": int((d > 0).sum()), "p": p,
                     "n_pool_median": float(cv[cv.strategy == s].n_pool.median())})
    R = pd.DataFrame(rows); R["q_bh"] = bh(R.p.fillna(1).values)
    for k, r in enumerate(R.itertuples()):
        col = ps.INK if r.q_bh < 0.05 else ps.INK3
        b.errorbar(r.gain_vs_SB, k, xerr=[[r.gain_vs_SB - r.ci_lo], [r.ci_hi - r.gain_vs_SB]], fmt="o", ms=3.5, color=col, mfc=ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1] if r.strategy != "insample" else ps.INK3, elinewidth=1)
        b.text(1.02, k, f"{r.wins}/{r.n} · {qtxt(r.q_bh)}", transform=b.get_yaxis_transform(), va="center", fontsize=5.3, color=col)
    b.axvline(0, color=ps.AXIS, lw=0.6); b.set_yticks(range(len(R))); b.set_yticklabels([short1(s) for s in R.strategy], fontsize=5.8)
    b.invert_yaxis(); b.set_xlabel("Gain over standard Rothermel (Δ Sørensen, 95 % CI)"); ps.panel(b, "B", x=-0.42)
    return f, R


# ------------------------------------------------------------------------------------------------ Fig 14 generalisation gap
def fig14(cv, W):
    tr = sorted(W.index); xy = EV.loc[tr, ["x", "y"]].values / 1000
    Dm = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)); np.fill_diagonal(Dm, np.inf); nn = pd.Series(Dm.min(1), index=tr)
    f, (a, b) = plt.subplots(1, 2, figsize=(ps.DOUBLE, ps.DOUBLE * 0.38), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1.1]))
    rows = []
    for s in [c for c in ORDER if c in W.columns and c not in ("insample", "temporal")]:
        d = (W[s] - W["insample"]).dropna(); mu, lo, hi = boot(d.values)
        rows.append({"strategy": s, "gap": mu, "ci_lo": lo, "ci_hi": hi, "n": len(d), "n_pool": float(cv[cv.strategy == s].n_pool.mean())})
    G = pd.DataFrame(rows)
    for k, r in enumerate(G.itertuples()):
        a.errorbar(r.gap, k, xerr=[[r.gap - r.ci_lo], [r.ci_hi - r.gap]], fmt="o", ms=4, color=ps.INK, mfc=ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1], elinewidth=0.9)
    a.axvline(0, color=ps.AXIS, lw=0.6); a.set_yticks(range(len(G)))
    a.set_yticklabels([f"{short1(r.strategy)}\n({r.n_pool:.0f} fires pooled)" for r in G.itertuples()], fontsize=5.8); a.invert_yaxis()
    a.tick_params(axis="y", length=0); a.set_xlabel("Generalisation gap: Sørensen minus in-sample (95 % CI)"); ps.panel(a, "A", x=-0.42)
    g = (W["lofo"] - W["SB"]).dropna(); x = nn.reindex(g.index)
    b.scatter(x, g, s=12, color=ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1], edgecolor="white", lw=0.3, zorder=3)
    from statsmodels.nonparametric.smoothers_lowess import lowess
    lw = lowess(g.values, np.log10(x.values), frac=0.8); b.plot(10 ** lw[:, 0], lw[:, 1], color=ps.INK, lw=1); b.set_xscale("log")
    b.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]); b.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"]); b.xaxis.set_minor_formatter(plt.NullFormatter())
    from scipy.stats import spearmanr
    rho, p = spearmanr(x, g); b.axhline(0, color=ps.AXIS, lw=0.6)
    b.set_xlabel("Distance to the nearest other training fire (km, log scale)"); b.set_ylabel("Leave-one-fire-out gain\nover standard Rothermel")
    b.set_title(f"ρ = {rho:+.2f} (p = {p:.2g}), n = {len(g)}".replace("-", "−"), fontsize=5.8, loc="left", color=ps.INK2); ps.panel(b, "B", x=-0.25)
    return f, G


# ------------------------------------------------------------------------------------------------ Figs 15-17 helpers
def reps(): return json.load(open(os.path.join(GEN, "representative_fires.json")))["fires"]


def perim(eid):
    p = pyogrio.read_dataframe(os.path.join(ps.SM, "events", "observations.gpkg"), layer="perimeters")
    p = p[p.event_id == eid]; return p.to_crs(27700) if len(p) else None


def window(arrs, pad=12):
    m = np.zeros(arrs[0].shape, bool)
    for a in arrs: m |= a
    jj, ii = np.where(m); s = max(np.ptp(jj), np.ptp(ii)) + 2 * pad
    j0 = int(np.clip(jj.min() - pad - (s - np.ptp(jj) - 2 * pad) // 2, 0, max(m.shape[0] - s - 1, 0))); i0 = int(np.clip(ii.min() - pad - (s - np.ptp(ii) - 2 * pad) // 2, 0, max(m.shape[1] - s - 1, 0)))
    return slice(j0, j0 + s), slice(i0, i0 + s)


FNAME = {"ln_adj_dominant": "Fuel factor (dominant fuel)", "ln_c_w": "Wind multiplier c$_w$", "ln_c_s": "Slope multiplier c$_s$",
         "wind_speed_scale": "Wind speed ×0.8–1.2", "wind_dir_offset_deg": "Wind direction ±20°", "moisture_offset_pp": "Fuel moisture ±2 pp",
         "dead_moisture_pct": "Dead-fuel moisture", "live_herb_pct": "Live-herb moisture", "wind10_ms": "10 m wind speed", "slope_deg": "Slope",
         "ln_adj": "Fuel factor", "ln_c_w_point": "Wind multiplier", "ln_c_s_point": "Slope multiplier"}


def fig15():
    ids = reps(); f, axs = plt.subplots(len(ids), 2, figsize=(ps.DOUBLE, ps.DOUBLE * 0.27 * len(ids) + 0.3), squeeze=False, gridspec_kw=dict(wspace=0.95, hspace=0.55, left=0.19, right=0.975, top=0.95, bottom=0.07))
    out = []
    for r, eid in enumerate(ids):
        S = json.load(open(os.path.join(GEN, f"sens_{eid}.json"))); O = pd.DataFrame(S["oat"]); base = S["base"]["burned_sorensen"]
        rg = O.groupby("factor").burned_sorensen.agg(["min", "max"]); rg["span"] = rg["max"] - rg["min"]; rg = rg.sort_values("span")
        ax = axs[r, 0]
        for k, (nm, v) in enumerate(rg.iterrows()):
            lo_ = O[(O.factor == nm)].sort_values("value").burned_sorensen.values
            ax.barh(k, v["max"] - v["min"], left=v["min"], color=ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1], alpha=0.75, height=0.6)
            ax.plot([lo_[0]], [k], "<", ms=3, color=ps.INK); ax.plot([lo_[-1]], [k], ">", ms=3, color=ps.INK)
        pad_ = 0.06 * (rg["max"].max() - rg["min"].min()); ax.set_xlim(rg["min"].min() - pad_, rg["max"].max() + pad_)
        ax.axvline(base, color=ps.INK, lw=0.7); ax.set_yticks(range(len(rg))); ax.set_yticklabels([FNAME[n] for n in rg.index], fontsize=5.6)
        ax.set_xlabel("Forecast Sørensen (◂ low end · high end ▸ of the factor range)")
        ax.set_title(f"Fire {eid} ({EV.zone[eid]}, {S['dominant_fuel'].split(' (')[0]}): base Sørensen {base:.2f}", fontsize=5.8, loc="left", color=ps.INK2)
        ps.panel(ax, f"A{r + 1}", x=-0.62)
        ax = axs[r, 1]; M = S["morris"]["ln_burned_area"]; names = S["morris"]["names"]
        order = np.argsort(M["mu_star"])                                       # ranked dot plot: no label collisions
        for k, i in enumerate(order):
            nm = names[i]
            ax.errorbar(M["mu_star"][i], k, xerr=M["mu_star_conf"][i], fmt="o", ms=3.5, color=ps.INK, mfc=ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1], elinewidth=0.6,
                        label="μ* (overall effect, bootstrap CI)" if k == 0 else None)
            ax.plot(M["sigma"][i], k, "D", ms=3, mfc="white", mec=ps.INK, mew=0.6, label="σ (non-linearity or interaction)" if k == 0 else None)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([FNAME[names[i]].split(" ×")[0].split(" ±")[0] for i in order], fontsize=5.6)
        for i, nm in enumerate(names):
            out.append({"event_id": eid, "factor": nm, "mu_star_lnA": M["mu_star"][i], "mu_star_conf": M["mu_star_conf"][i], "sigma_lnA": M["sigma"][i],
                        "oat_span_sorensen": float(rg.span.get(nm, np.nan))})
        lim = max(max(np.add(M["mu_star"], M["mu_star_conf"])), max(M["sigma"])) * 1.08; ax.set_xlim(0, lim); ax.set_ylim(-0.6, len(names) - 0.4)
        ax.tick_params(axis="y", length=0); ax.set_xlabel("Morris elementary effect on ln burned area")
        if r == 0: ax.legend(fontsize=5, frameon=False, loc="lower right", handletextpad=0.3)
        ax.set_title(f"Morris screening, {S['n_morris_runs']} model runs", fontsize=5.6, loc="left", color=ps.INK2); ps.panel(ax, f"B{r + 1}", x=-0.62)
    return f, pd.DataFrame(out)


XL = {"dead_moisture_pct": "Dead fuel\nmoisture", "live_herb_pct": "Live herb\nmoisture", "wind10_ms": "10 m wind\nspeed", "slope_deg": "Slope",
      "ln_adj": "Fuel\nfactor", "ln_c_w": "Wind\nmultiplier c$_w$", "ln_c_s": "Slope\nmultiplier c$_s$"}


def fig16():
    So = pd.read_csv(os.path.join(GEN, "sobol_point_ros.csv")); ids = reps()
    f = plt.figure(figsize=(ps.DOUBLE, ps.DOUBLE * 0.66)); a = f.add_axes([0.20, 0.47, 0.62, 0.46])
    fu = list(dict.fromkeys(So.fuel)); fa = list(dict.fromkeys(So.factor))
    ST = So.pivot(index="fuel", columns="factor", values="ST").loc[fu, fa]; S1 = So.pivot(index="fuel", columns="factor", values="S1").loc[fu, fa]
    im = a.imshow(ST.values, cmap=ps.PERF, vmin=0, vmax=max(0.6, ST.values.max()), aspect="auto")
    for i in range(len(fu)):
        for j in range(len(fa)):
            v = ST.values[i, j]; a.text(j, i, f"{v:.2f}\n({0 if abs(S1.values[i, j]) < 0.005 else S1.values[i, j]:.2f})", ha="center", va="center", fontsize=4.8, color="white" if v > 0.35 else ps.INK)
    a.set_xticks(range(len(fa))); a.set_xticklabels([XL.get(x, FNAME.get(x, x)) for x in fa], fontsize=5.4)
    fm = So.drop_duplicates("fuel").set_index("fuel").fuel_model
    a.set_yticks(range(len(fu))); a.set_yticklabels([f"{x.split(' (')[0]} ({fm[x]})" for x in fu], fontsize=5.6)
    cb = f.colorbar(im, cax=f.add_axes([0.84, 0.47, 0.012, 0.46])); cb.outline.set_visible(False); cb.set_label("Total-order Sobol index S$_T$ (first-order S$_1$ in brackets)", fontsize=5.8)
    a.set_title("Point head-fire ROS, spreading regime (dead moisture 4 % to 0.95 × extinction); N = 2048 Saltelli", fontsize=5.8, loc="left", color=ps.INK2)
    ps.panel(a, "A", x=-0.3, y=1.04)
    for k, eid in enumerate(ids):
        ax = f.add_axes([0.02 + k * 0.305, 0.01, 0.27, 0.31]); z = np.load(os.path.join(GEN, f"sens_map_{eid}.npz")); u = np.load(os.path.join(GEN, f"unc_{eid}.npz"))
        bf = z["burn_freq"].astype(float); ob = u["observed"].astype(bool); assert ob.shape == bf.shape; sl = window([bf > 0, ob]); x0, y1 = float(u["x0"]), float(u["y1"])
        ext = (x0 + sl[1].start * 30, x0 + sl[1].stop * 30, y1 - sl[0].stop * 30, y1 - sl[0].start * 30)
        im2 = ax.imshow(np.ma.masked_less_equal(bf[sl], 0), extent=ext, cmap=ps.UNC, vmin=0, vmax=1, interpolation="nearest")
        p = perim(eid)
        if p is not None: p.boundary.plot(ax=ax, color=ps.INK, lw=0.6)
        ps.clean_map(ax); ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Fire {eid}", fontsize=5.8, pad=2); ps.panel(ax, f"B{k + 1}", x=0.0, y=1.08)
    cb = f.colorbar(im2, cax=f.add_axes([0.925, 0.04, 0.008, 0.26])); cb.outline.set_visible(False); cb.set_label("Share of Morris runs\nburning the cell", fontsize=5.4); cb.ax.tick_params(labelsize=5)
    return f, So


def fig17():
    ids = reps(); f = plt.figure(figsize=(ps.DOUBLE, ps.DOUBLE * 0.56)); rel = []; sk = []
    for k, eid in enumerate(ids):
        u = np.load(os.path.join(GEN, f"unc_{eid}.npz")); bp = u["burn_prob"].astype(float); obs = u["observed"].astype(bool); seed = u["seed_fp"].astype(bool)
        sl = window([bp > 0, obs]); x0, y1 = float(u["x0"]), float(u["y1"]); ext = (x0 + sl[1].start * 30, x0 + sl[1].stop * 30, y1 - sl[0].stop * 30, y1 - sl[0].start * 30)
        ax = f.add_axes([0.01 + k * 0.235, 0.46, 0.22, 0.47]); im = ax.imshow(np.ma.masked_less_equal(bp[sl], 0), extent=ext, cmap=ps.UNC, vmin=0, vmax=1, interpolation="nearest")
        X, Y = np.meshgrid(ext[0] + (np.arange(bp[sl].shape[1]) + 0.5) * 30, ext[3] - (np.arange(bp[sl].shape[0]) + 0.5) * 30)
        ax.contour(X, Y, obs[sl].astype(float), levels=[0.5], colors=["#c4581c"], linewidths=0.8)
        ax.contour(X, Y, seed[sl].astype(float), levels=[0.5], colors=[ps.INK], linewidths=0.5, linestyles="dashed")
        ps.clean_map(ax); ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_title(f"Fire {eid}: B = {int(u['B'])} parameter sets", fontsize=5.8, pad=2)
        ps.panel(ax, f"A{k + 1}", x=0.0, y=1.0)
        # Reliability over the cells the ensemble can burn (p > 0). Selecting cells by "p > 0 or observed" would make every p = 0 cell an
        # observed cell, so the observed area the ensemble never reaches is reported separately as a miss share.
        inside = bp > 0; v = bp[inside]; o = obs[inside]; miss = float(obs[~inside].sum() / max(obs.sum(), 1))
        for lo_ in np.arange(0, 1, 0.1):
            s = (v > lo_ + 1e-9) & (v <= lo_ + 0.1 + 1e-9)
            if s.sum() >= 20: rel.append({"event_id": eid, "bin_mid": lo_ + 0.05, "pred": v[s].mean(), "obs": o[s].mean(), "n_cells": int(s.sum())})
        sk.append({"event_id": eid, "base": float(u["base_skill"]), **dict(zip(["p2.5", "p50", "p97.5"], np.percentile(u["skill"], [2.5, 50, 97.5]))),
                   "obs_share_outside_ensemble": miss, "brier_inside": float(np.mean((v - o) ** 2))})
    cb = f.colorbar(im, cax=f.add_axes([0.715, 0.50, 0.008, 0.40])); cb.outline.set_visible(False); cb.set_label("Burn probability at fire end", fontsize=5.6)
    R = pd.DataFrame(rel); K = pd.DataFrame(sk).set_index("event_id"); a = f.add_axes([0.08, 0.08, 0.36, 0.28]); a.plot([0, 1], [0, 1], color=ps.AXIS, lw=0.7)
    for k, (eid, g) in enumerate(R.groupby("event_id")):
        a.plot(g.pred, g.obs, marker="osD"[k % 3], ms=3, lw=0.8, color=[ps.INK, ps.INK2, ps.INK3][k % 3], label=f"Fire {eid} ({K.obs_share_outside_ensemble[eid] * 100:.0f} % of observed area at p = 0)")
    a.set_xlabel("Forecast burn probability (cells with p > 0)"); a.set_ylabel("Observed burned fraction"); a.set_xlim(0, 1); a.set_ylim(0, 1); a.legend(fontsize=5, frameon=False, loc="upper left"); ps.panel(a, "B", x=-0.2)
    K = K.reset_index(); b = f.add_axes([0.58, 0.08, 0.38, 0.28])
    for k, r in enumerate(K.itertuples()):
        b.plot([r[3], r[5]], [k, k], color=ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1], lw=2.2, solid_capstyle="butt"); b.plot(r.base, k, "D", ms=3.5, color=ps.INK)
    b.set_yticks(range(len(K))); b.set_yticklabels([f"Fire {e}" for e in K.event_id], fontsize=5.6); b.set_xlabel("Forecast Sørensen: bootstrap 95 % range (bar), leave-one-fire-out (◆)")
    ps.panel(b, "C", x=-0.2)
    f.text(0.81, 0.70, "Orange line: observed\nburned area\n\nDashed line: forecast\nseed (≤ 24 h)", fontsize=5.5, color=ps.INK2, va="center")
    return f, R, K


# ------------------------------------------------------------------------------------------------ Fig S1 Moran's I
def moran(z, Wm, perm=9999):
    rng = np.random.default_rng(20261211)                                   # own seed: result independent of call order
    z = z - z.mean(); S0 = Wm.sum(); I = len(z) / S0 * (z @ Wm @ z) / (z @ z)
    sims = np.array([(lambda zz: len(zz) / S0 * (zz @ Wm @ zz) / (zz @ zz))(rng.permutation(z)) for _ in range(perm)])
    return I, (np.sum(np.abs(sims - sims.mean()) >= abs(I - sims.mean())) + 1) / (perm + 1), -1 / (len(z) - 1), np.percentile(sims, [2.5, 97.5])


def figS1(cv, W):
    m = pd.read_json(os.path.join(ps.SM, "pinn_le", "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d).drop_duplicates(["event_id", "task", "model"], keep="last")
    rec = m[(m.task == "recon") & (m.model == "pinn_rothermel")].set_index("event_id")
    V = {"LOFO forecast gain over standard Rothermel": (W["lofo"] - W["SB"]).dropna(),
         "ln wind multiplier c$_w$ (PINN reconstruction)": rec.params.map(lambda p: np.log(json.loads(p)["c_w"])).reindex(W.index).dropna()}
    f, axs = plt.subplots(2, 2, figsize=(ps.DOUBLE, ps.DOUBLE * 0.62), gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.34, hspace=0.42)); rows = []
    for r, (lab, v) in enumerate(V.items()):
        xy = EV.loc[v.index, ["x", "y"]].values / 1000; D = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        res = v - v.groupby(EV.zone.reindex(v.index)).transform("mean")                    # residual after the zone mean
        ax = axs[r, 0]; ENGL.plot(ax=ax, color="#f3f3f1", ec=ps.AXIS, lw=0.3); vm = np.abs(res).max()
        sc = ax.scatter(xy[:, 0] * 1000, xy[:, 1] * 1000, c=res, cmap=ps.CORR, norm=TwoSlopeNorm(0, -vm, vm), s=16, edgecolor=ps.INK, lw=0.3, zorder=3)
        ps.clean_map(ax); cbb = f.colorbar(sc, ax=ax, fraction=0.04, pad=0.01); cbb.outline.set_visible(False); cbb.ax.tick_params(labelsize=5)
        ax.set_title(lab + "\nresidual after zone mean", fontsize=5.6, pad=2); ps.panel(ax, f"{'AB'[r]}1", x=0.0, y=1.17)
        Wi = np.where(D > 0, 1 / np.maximum(D, 1), 0); I, p, EI, ci = moran(res.values, Wi)
        rows.append({"variable": lab, "weights": "inverse distance", "n": len(res), "I": I, "EI": EI, "p_perm": p})
        bands = [(0, 25), (25, 50), (50, 100), (100, 200), (200, 400)]; ax = axs[r, 1]
        BR = []
        for k, (lo_, hi_) in enumerate(bands):
            Wb = ((D > lo_) & (D <= hi_)).astype(float)
            if Wb.sum() < 4: continue
            Ib, pb, EIb, cib = moran(res.values, Wb); BR.append((k, lo_, hi_, Wb, Ib, pb, EIb, cib))
        qb = bh(np.array([b_[5] for b_ in BR]))                                  # BH across the distance bands of this variable
        for (k, lo_, hi_, Wb, Ib, pb, EIb, cib), qq in zip(BR, qb):
            ax.plot([k, k], cib, color=ps.GRID, lw=4, solid_capstyle="butt"); ax.plot(k, Ib, "o", ms=4, color=ps.INK if qq < 0.05 else ps.INK3)
            rows.append({"variable": lab, "weights": f"band {lo_}-{hi_} km", "n_pairs": int(Wb.sum() / 2), "I": Ib, "EI": EIb, "p_perm": pb, "q_bh_bands": qq})
        ax.axhline(-1 / (len(res) - 1), color=ps.AXIS, lw=0.6, ls=(0, (2, 2))); ax.set_xticks(range(len(bands))); ax.set_xticklabels([f"{a}–{b}" for a, b in bands])
        ax.set_xlabel("Distance band (km)"); ax.set_ylabel("Moran's I"); ax.set_title(f"Global (inverse distance): I = {I:+.2f}, p = {p:.2g}; black = BH q < 0.05 across bands".replace("-", "−", 1) if I < 0 else
                                                                                    f"Global (inverse distance): I = {I:+.2f}, p = {p:.2g}; black = BH q < 0.05 across bands", fontsize=5.6, loc="left", color=ps.INK2)
        ps.panel(ax, f"{'AB'[r]}2", x=-0.12)
    return f, pd.DataFrame(rows)


if __name__ == "__main__":
    which = sys.argv[1:] or ["12", "13", "14", "15", "16", "17", "S1"]
    cv, W = load_cv() if os.path.exists(os.path.join(GEN, "cv_metrics.jsonl")) else (None, None)
    if "12" in which: f, t = fig12(cv); ps.export(f, "05_Spatial_Cross_Validation", "Fig12_cv_design"); ps.log("Fig12_cv_design", {"example_target": int(t)})
    if "13" in which: f, R = fig13(cv, W); ps.export(f, "05_Spatial_Cross_Validation", "Fig13_cv_performance"); ps.save_data(R, "fig13_cv_gain_vs_SB"); print(R.round(3).to_string())
    if "14" in which: f, G = fig14(cv, W); ps.export(f, "05_Spatial_Cross_Validation", "Fig14_generalisation_gap"); ps.save_data(G, "fig14_generalisation_gap"); print(G.round(3).to_string())
    if "15" in which: f, O = fig15(); ps.export(f, "06_Sensitivity_Analysis", "Fig15_oat_morris"); ps.save_data(O, "fig15_morris_oat")
    if "16" in which: f, So = fig16(); ps.export(f, "06_Sensitivity_Analysis", "Fig16_sobol_spatial_sensitivity"); ps.save_data(So, "fig16_sobol_point_ros")
    if "17" in which: f, R, K = fig17(); ps.export(f, "07_Uncertainty_Quantification", "Fig17_parameter_uncertainty"); ps.save_data(R, "fig17_reliability"); ps.save_data(K, "fig17_skill_bootstrap")
    if "S1" in which: f, M = figS1(cv, W); ps.export(f, "10_Supplementary_Figures", "FigS1_residual_morans_I"); ps.save_data(M, "figS1_morans_I"); print(M.round(3).to_string())
    if cv is not None: ps.save_data(W.reset_index(), "fig13_cv_sorensen_by_fire")
