"""Correlation suite (Figs 1-4). Unit of analysis = one fire event (never pixels).

Fig 1  clustered correlation structure: 5 variable groups; within-group order by hierarchical clustering (average
       linkage on 1-|rho|); upper triangle = Spearman rho glyph (area ~ |rho|, colour = sign/strength, ring = BH q < 0.05);
       lower triangle = 95 % event-bootstrap CI of rho (bar; grey if it spans 0).
Fig 2  association network: edges = |rho| >= 0.5 AND BH q < 0.01 (documented threshold); node size = strength
       (sum |rho| of retained edges); colour + marker shape = group; grouped circular layout.
Fig 3  nonlinear dependence between the fires' descriptors and model outcomes: LOWESS (event-bootstrap band), GAM
       partial effect (95 % CI), Spearman rho, distance correlation and mutual information with permutation p.
Fig 4  inference summary: forest plot (rho, bootstrap CI, BH q) for every outcome x descriptor test; q vs effect size;
       missing-data map (fires x descriptors).
Spearman is primary (monotonic, robust to the skewed size variables); Kendall tau-b and Pearson on log-transformed
size variables are written to FIGURE_DATA as robustness columns. Categorical fields (zone, tier) are not correlated.
Fuel shares are compositional (they sum to 1 with the non-burnable share): negative rho between shares is partly closure.
Usage: python fig_correlation_suite.py [--outcomes]   (Figs 3-4 need the model results; flagged INTERIM until final)
"""
import os, sys, json, argparse, textwrap
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau, pearsonr
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pubstyle as ps

SPREAD = os.path.join(ps.ROOT, r"scripts\spread"); sys.path.insert(0, SPREAD)
OUTF = "03_Correlation_Analysis"
rng = np.random.default_rng(20261209)
GROUPS = {"Weather": ["ws_mean_ms", "ws_max_ms", "wind_steadiness", "t2m_mean_c", "rh_min_pct", "emc_mean_pct", "emc_min_pct",
                      "rain_30d_mm", "dry_days_30d", "tasmax_7d_c"],
          "Fuel": ["share_semi-natural_grassland", "share_improved_grassland", "share_heather", "share_bog", "share_bracken",
                   "share_fen_marsh_swamp", "share_scrub", "share_woodland", "share_arable", "peat_share"],
          "Fire": ["duration_h", "n_overpasses", "n_detections", "envelope_ha"],
          "Timing": ["year", "month", "doy"],
          "Terrain-wind": ["elev_mean_m", "relief_m", "slope_mean_deg", "slope_p90_deg", "cfd_speedup_mean", "cfd_speedup_cv"]}
LAB = {"ws_mean_ms": "Wind speed, mean", "ws_max_ms": "Wind speed, max", "wind_steadiness": "Wind steadiness",
       "t2m_mean_c": "Air temperature", "rh_min_pct": "Relative humidity, min", "emc_mean_pct": "Fuel moisture, mean",
       "emc_min_pct": "Fuel moisture, min", "rain_30d_mm": "Rain, prior 30 d", "dry_days_30d": "Dry days, prior 30 d",
       "tasmax_7d_c": "Max. temperature, prior 7 d", "share_semi-natural_grassland": "Semi-natural grass", "share_improved_grassland": "Improved grass",
       "share_heather": "Heather", "share_bog": "Bog", "share_bracken": "Bracken", "share_fen_marsh_swamp": "Fen / marsh",
       "share_scrub": "Scrub", "share_woodland": "Woodland", "share_arable": "Arable", "peat_share": "Peat",
       "duration_h": "Duration", "n_overpasses": "VIIRS overpasses", "n_detections": "VIIRS detections", "envelope_ha": "Burned envelope",
       "year": "Year", "month": "Month", "doy": "Day of year", "elev_mean_m": "Elevation", "relief_m": "Relief",
       "slope_mean_deg": "Slope, mean", "slope_p90_deg": "Slope, 90th pct", "cfd_speedup_mean": "CFD speed-up, mean",
       "cfd_speedup_cv": "CFD speed-up, CV"}
SHAPE = {"Weather": "o", "Fuel": "s", "Fire": "D", "Timing": "^", "Terrain-wind": "h"}
LOGV = {"envelope_ha", "n_detections", "duration_h", "n_overpasses"}


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); i = np.where(np.isfinite(p))[0]
    if not len(i): return q
    o = i[np.argsort(p[i])]; r = p[o] * len(i) / np.arange(1, len(i) + 1)
    q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1); return q


def boot_rho(a, b, B=2000):
    """Percentile CI of Spearman rho, resampling fires (vectorised: rank each resample, then row-wise Pearson)."""
    from scipy.stats import rankdata
    d = pd.concat([a, b], axis=1).dropna().values; n = len(d)
    if n < 8: return np.nan, np.nan
    idx = rng.integers(0, n, (B, n))
    ra, rb = rankdata(d[idx, 0], axis=1), rankdata(d[idx, 1], axis=1)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    return np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def ordered_vars(X):
    order = []
    for g, vs in GROUPS.items():
        vs = [v for v in vs if v in X]
        if len(vs) > 2:
            D = 1 - X[vs].corr(method="spearman").abs().values; np.fill_diagonal(D, 0)
            vs = [vs[i] for i in leaves_list(linkage(squareform(D, checks=False), "average"))]
        order += [(g, v) for v in vs]
    return order


def pair_table(X, order):
    rows = []
    vs = [v for _, v in order]
    for i, a in enumerate(vs):
        for b in vs[i + 1:]:
            d = X[[a, b]].dropna()
            r, p = spearmanr(d[a], d[b]); lo, hi = boot_rho(X[a], X[b])
            la = np.log10(d[a].clip(lower=1e-6)) if a in LOGV else d[a]; lb = np.log10(d[b].clip(lower=1e-6)) if b in LOGV else d[b]
            rows.append({"var_a": a, "var_b": b, "n": len(d), "spearman_rho": r, "p": p, "ci_lo": lo, "ci_hi": hi,
                         "kendall_tau_b": kendalltau(d[a], d[b]).statistic, "pearson_r_logsize": pearsonr(la, lb).statistic,
                         "missing_pairs": int(len(X) - len(d))})
    T = pd.DataFrame(rows); T["q_bh"] = bh(T.p.values); return T


def group_strip(ax, order, n):
    """Group colour strips just outside the matrix (left and top, inside the tick-label padding), group names on the
    right, thin separators between groups."""
    gs = [g for g, _ in order]; start = 0
    for k in range(1, n + 1):
        if k == n or gs[k] != gs[start]:
            c = ps.GROUP[gs[start]]
            ax.add_patch(plt.Rectangle((-1.02, start - 0.45), 0.36, k - start - 0.1, color=c, clip_on=False, lw=0))
            ax.add_patch(plt.Rectangle((start - 0.45, -1.02), k - start - 0.1, 0.36, color=c, clip_on=False, lw=0))
            ax.text(n - 0.5 + 0.45, (start + k - 1) / 2, gs[start], ha="left", va="center", fontsize=6.5, color=c, fontweight="bold")
            if k < n:
                ax.plot([-0.5, n - 0.5], [k - 0.5, k - 0.5], color=ps.INK3, lw=0.4, zorder=1)
                ax.plot([k - 0.5, k - 0.5], [-0.5, n - 0.5], color=ps.INK3, lw=0.4, zorder=1)
            start = k


def fig1(X, order, T):
    vs = [v for _, v in order]; n = len(vs); pos = {v: i for i, v in enumerate(vs)}
    f = plt.figure(figsize=(ps.DOUBLE, ps.DOUBLE * 0.93)); ax = f.add_axes([0.19, 0.04, 0.66, 0.70])
    norm = plt.Normalize(-1, 1)
    for r in T.itertuples():
        i, j = sorted((pos[r.var_a], pos[r.var_b]))
        # upper triangle (row i < col j): glyph
        rad = 0.47 * np.sqrt(abs(r.spearman_rho))
        ax.add_patch(plt.Circle((j, i), rad, color=ps.CORR(norm(r.spearman_rho)), lw=0, zorder=3))
        if r.q_bh < 0.05: ax.add_patch(plt.Circle((j, i), rad + 0.06, fill=False, ec=ps.INK, lw=0.45, zorder=4))
        # lower triangle (row j > col i): bootstrap CI of rho, drawn on a -1..1 scale across the cell
        if np.isfinite(r.ci_lo):
            # lower triangle: conservative effect = the 95 % bootstrap bound of rho nearest zero (blank if the CI spans 0)
            if r.ci_lo > 0 or r.ci_hi < 0:
                b = r.ci_lo if r.ci_lo > 0 else r.ci_hi; side = 0.9 * np.sqrt(abs(b))
                ax.add_patch(plt.Rectangle((i - side / 2, j - side / 2), side, side, color=ps.CORR(norm(b)), lw=0, zorder=3))
            else:
                ax.plot(i, j, ".", ms=1.2, color="#cdcdcd", zorder=2)
    for k in range(n): ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, color="#f4f4f4", lw=0, zorder=1))
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_aspect("equal")
    ax.set_yticks(range(n)); ax.set_yticklabels([LAB[v] for v in vs], fontsize=5.8)
    ax.set_xticks(range(n)); ax.set_xticklabels([LAB[v] for v in vs], fontsize=5.8, rotation=90)
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=9)
    for sp in ax.spines.values(): sp.set_visible(False)
    group_strip(ax, order, n)
    # legends: glyph scale, colour bar, CI key
    lax = f.add_axes([0.20, 0.80, 0.70, 0.0]); lax.axis("off")
    cax = f.add_axes([0.935, 0.14, 0.012, 0.40])
    cb = f.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ps.CORR), cax=cax); cb.outline.set_visible(False)
    cb.set_label("Spearman ρ", fontsize=6.5); cb.ax.tick_params(labelsize=5.8)
    kx = f.add_axes([0.905, 0.62, 0.09, 0.13]); kx.set_xlim(0, 1); kx.set_ylim(0, 1); kx.axis("off")
    for k, rv in enumerate([0.3, 0.6, 0.9]):
        kx.add_patch(plt.Circle((0.18, 0.82 - k * 0.22), 0.07 * np.sqrt(rv), color=ps.CORR(norm(rv)), lw=0, transform=kx.transAxes))
        kx.text(0.36, 0.82 - k * 0.22, f"|ρ| = {rv}", va="center", fontsize=5.6, transform=kx.transAxes)
    kx.add_patch(plt.Circle((0.18, 0.16), 0.06, fill=False, ec=ps.INK, lw=0.45, transform=kx.transAxes))
    kx.text(0.36, 0.16, "q < 0.05", va="center", fontsize=5.6, transform=kx.transAxes)
    kx.add_patch(plt.Rectangle((0.12, -0.1), 0.12, 0.12, color=ps.CORR(0.8), lw=0, transform=kx.transAxes, clip_on=False))
    kx.text(0.36, -0.04, "robust bound", va="center", fontsize=5.6, transform=kx.transAxes)
    f.text(0.03, 0.0, f"Upper triangle: Spearman ρ (area ∝ |ρ|); ring: Benjamini–Hochberg q < 0.05 over {len(T)} pairs; n = {len(X)} fires.\n"
                      f"Lower triangle: conservative effect, the 95 % event-bootstrap bound of ρ nearest 0 (square area ∝ |bound|; dot = CI includes 0).",
           fontsize=5.6, color=ps.INK2, va="bottom", linespacing=1.4)
    return f


def fig2(X, order, T, rmin=0.5, qmax=0.01):
    E = T[(T.spearman_rho.abs() >= rmin) & (T.q_bh < qmax)]
    vs = [v for _, v in order]; grp = dict((v, g) for g, v in order)
    strength = {v: E.loc[(E.var_a == v) | (E.var_b == v), "spearman_rho"].abs().sum() for v in vs}
    # grouped circular layout: groups in sectors, gap between groups
    n = len(vs); gaps = len(GROUPS); step = 2 * np.pi / (n + gaps * 1.2); ang = {}; a = np.pi / 2; prev = None
    for g, v in order:
        if prev is not None and g != prev: a -= 1.2 * step
        ang[v] = a; a -= step; prev = g
    P = {v: np.array([np.cos(t), np.sin(t)]) for v, t in ang.items()}
    f, ax = plt.subplots(figsize=(ps.ONEHALF, ps.ONEHALF * 0.98))
    for r in E.sort_values("spearman_rho", key=abs).itertuples():
        p0, p1 = P[r.var_a], P[r.var_b]; mid = (p0 + p1) / 2 * 0.35                                  # quadratic Bezier towards centre
        t = np.linspace(0, 1, 40)[:, None]; curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
        ax.plot(curve[:, 0], curve[:, 1], color=ps.CORR(0.92 if r.spearman_rho > 0 else 0.08), lw=0.4 + 2.6 * (abs(r.spearman_rho) - rmin) / (1 - rmin),
                alpha=0.85, solid_capstyle="round", zorder=2)
    smax = max(strength.values()) or 1
    for v in vs:
        g = grp[v]; s = 18 + 160 * strength[v] / smax
        ax.scatter(*P[v], s=s, marker=SHAPE[g], color=ps.GROUP[g], edgecolor="white", linewidth=0.6, zorder=3)
        t = ang[v]; ha = "left" if np.cos(t) >= 0 else "right"; rot = np.degrees(t) if np.cos(t) >= 0 else np.degrees(t) + 180
        ax.text(*(P[v] * 1.09), LAB[v], ha=ha, va="center", rotation=rot, rotation_mode="anchor", fontsize=5.8,
                color=ps.INK if strength[v] > 0 else ps.INK3)
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.75, 1.75); ax.set_aspect("equal"); ax.axis("off")
    hand = [Line2D([], [], marker=SHAPE[g], ls="", color=c, ms=5, label=g) for g, c in ps.GROUP.items()]
    hand += [Line2D([], [], color=ps.CORR(0.92), lw=1.8, label="positive ρ"), Line2D([], [], color=ps.CORR(0.08), lw=1.8, label="negative ρ")]
    ax.legend(handles=hand, loc="lower left", bbox_to_anchor=(-0.02, -0.04), ncol=1, fontsize=5.8, handletextpad=0.4)
    ax.text(1.72, -1.72, f"Edges: |ρ| ≥ {rmin}, BH q < {qmax} ({len(E)} of {len(T)} pairs)\nNode size: strength (Σ|ρ| of edges)\n"
                         f"Width ∝ |ρ|; n = {len(X)} fires", ha="right", va="bottom", fontsize=5.6, color=ps.INK2)
    return f, E, strength


# ------------------------------------------------------------------------------------------------ outcome figures
def dcor(x, y):
    def cen(a):
        D = np.abs(a[:, None] - a[None, :]); return D - D.mean(0) - D.mean(1)[:, None] + D.mean()
    A, B = cen(x), cen(y); v = (A * B).mean(); return np.sqrt(max(v, 0) / np.sqrt((A * A).mean() * (B * B).mean()))


def perm_p(stat, x, y, k=999):
    s0 = stat(x, y); c = sum(stat(x, rng.permutation(y)) >= s0 for _ in range(k)); return s0, (c + 1) / (k + 1)


UNIT = {"emc_mean_pct": "Fuel moisture (EMC), mean (%)", "ws_mean_ms": "Wind speed, mean (m s$^{-1}$)", "relief_m": "Relief, p95 − p5 (m)",
        "peat_share": "Peat share of burned envelope", "n_detections": "VIIRS detections (count)"}
LOGX = {"relief_m", "n_detections", "envelope_ha", "duration_h"}


def mfmt(v, d=2):
    return f"{v:+.{d}f}".replace("-", "−")


def pfmt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.2g}"


def olab(y):
    return y.replace("log ", "ln ").replace("c_w", "$c_w$")


def fig3(X, Y, note):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    from statsmodels.gam.api import GLMGam, BSplines
    from sklearn.feature_selection import mutual_info_regression
    panels = [("Forecast gain over standard Rothermel", "emc_mean_pct"), ("Forecast gain over standard Rothermel", "ws_mean_ms"),
              ("Forecast gain over standard Rothermel", "relief_m"), ("log wind multiplier c_w", "peat_share"),
              ("log wind multiplier c_w", "ws_mean_ms"), ("Reconstruction skill, PINN", "n_detections")]
    f, axs = plt.subplots(2, 3, figsize=(ps.DOUBLE, ps.DOUBLE * 0.62)); rows = []
    C1 = ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1]
    for k, (ax, (yv, xv)) in enumerate(zip(axs.ravel(), panels)):
        ps.panel(ax, "ABCDEF"[k], x=-0.2, y=1.13)
        d = pd.concat([X[xv], Y[yv]], axis=1).dropna() if yv in Y else pd.DataFrame()
        if len(d) < 10:
            ax.text(0.5, 0.5, f"Not yet estimable (n = {len(d)} fires)", ha="center", va="center", transform=ax.transAxes, color=ps.INK3)
            ax.axis("off"); continue
        x0, y = d.iloc[:, 0].values.astype(float), d.iloc[:, 1].values.astype(float)
        x = np.log10(x0.clip(min=1)) if xv in LOGX else x0
        xs = np.linspace(x.min(), x.max(), 60)
        B = np.array([np.interp(xs, *lowess(y[i], x[i], frac=0.8, return_sorted=True).T)
                      for i in (rng.integers(0, len(x), len(x)) for _ in range(300))])
        lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
        ax.fill_between(xs, lo, hi, color=C1, alpha=0.16, lw=0)
        ax.plot(xs, np.interp(xs, *lowess(y, x, frac=0.8, return_sorted=True).T), color=C1, lw=1.2)
        try:
            bs = BSplines(x[:, None], df=[4], degree=[3]); g = GLMGam(y, exog=np.ones((len(x), 1)), smoother=bs, alpha=[1.0]).fit()
            pv = g.get_prediction(exog=np.ones((len(xs), 1)), exog_smooth=xs[:, None]).summary_frame()
            ax.plot(xs, pv["mean"], color=ps.INK, lw=0.8, ls=(0, (3, 1.5)))
            ax.fill_between(xs, pv["mean_ci_lower"], pv["mean_ci_upper"], color=ps.INK, alpha=0.07, lw=0)
            edf = float(np.sum(g.edf))
        except Exception:
            edf = np.nan
        ax.scatter(x, y, s=9, color=ps.INK, alpha=0.8, lw=0, zorder=3)
        if "gain" in yv: ax.axhline(0, color=ps.AXIS, lw=0.6, zorder=0)
        pad = 0.08 * (y.max() - y.min()); ax.set_ylim(min(y.min(), lo.min()) - pad, max(y.max(), hi.max()) + pad)
        if xv in LOGX:
            t = [v for v in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000] if x0.min() * 0.8 <= v <= x0.max() * 1.25]
            ax.set_xticks(np.log10(t)); ax.set_xticklabels([str(v) for v in t])
        rho, prho = spearmanr(x0, y); dc, pdc = perm_p(dcor, x, y)
        mi, pmi = perm_p(lambda a, b: mutual_info_regression(a[:, None], b, n_neighbors=3, random_state=0)[0], x, y, k=199)
        ax.set_title(f"ρ = {mfmt(rho)} (p {pfmt(prho)}) · dCor = {dc:.2f} (p {pfmt(pdc)})\n"
                     f"MI = {mi:.2f} nats (p {pfmt(pmi)}) · n = {len(x)} fires", fontsize=5.6, loc="left", color=ps.INK2, pad=3)
        ax.set_xlabel(UNIT.get(xv, LAB.get(xv, xv))); ax.set_ylabel(olab(yv), fontsize=6.3)
        rows.append({"outcome": yv, "descriptor": xv, "x_scale": "log10" if xv in LOGX else "linear", "n": len(x), "spearman_rho": rho,
                     "p_spearman": prho, "dcor": dc, "p_dcor_perm": pdc, "mi_nats": mi, "p_mi_perm": pmi, "gam_edf": edf})
    hand = [plt.matplotlib.patches.Patch(color=C1, alpha=0.3, lw=0, label="LOWESS, 95 % event-bootstrap band"),
            Line2D([], [], color=C1, lw=1.2, label="LOWESS (span 0.8)"),
            Line2D([], [], color=ps.INK, lw=0.8, ls=(0, (3, 1.5)), label="GAM, cubic B-spline (df 4), 95 % CI"),
            Line2D([], [], marker="o", ls="", ms=3, color=ps.INK, label="Fire")]
    f.legend(handles=hand, loc="lower left", ncol=4, fontsize=5.8, bbox_to_anchor=(0.01, 0.018), frameon=False)
    if note: f.text(0.99, 0.005, "INTERIM: " + note, ha="right", fontsize=5.6, color="#b03a2e")
    f.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.2); return f, pd.DataFrame(rows)


def fig4(X, Y, note):
    keep = [v for _, v in ordered_vars(X)]; rows = []
    for yv in Y:
        for xv in keep:
            d = pd.concat([Y[yv], X[xv]], axis=1).dropna()
            if len(d) < 10: continue
            r, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1]); lo, hi = boot_rho(Y[yv], X[xv], B=1000)
            rows.append({"outcome": yv, "descriptor": xv, "n": len(d), "rho": r, "p": p, "ci_lo": lo, "ci_hi": hi})
    D = pd.DataFrame(rows); D["q_bh"] = D.groupby("outcome").p.transform(lambda s: pd.Series(bh(s.values), index=s.index))
    outs = [y for y in Y.columns if y in set(D.outcome)]
    TK, TL = [-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "0.5", "1"]
    f = plt.figure(figsize=(ps.DOUBLE, ps.DOUBLE * 0.66))
    axA = f.add_axes([0.15, 0.08, 0.31, 0.86]); axB = f.add_axes([0.73, 0.44, 0.25, 0.48]); axC = f.add_axes([0.73, 0.08, 0.25, 0.19])
    # A: forest plot, four smallest-p descriptors per outcome, one header row per outcome
    yy, labs, k = [], [], 0
    for o in outs:
        axA.text(-0.99, k, f"{olab(o)} (n = {int(D[D.outcome == o].n.max())})", fontsize=6, fontweight="bold", va="center", color=ps.INK)
        if k: axA.axhline(k - 0.6, color=ps.GRID, lw=0.6)
        k += 1
        for r in D[D.outcome == o].nsmallest(4, "p").sort_values("rho").itertuples():
            sig = r.q_bh < 0.05; c = ps.CORR(0.9 if r.rho > 0 else 0.1) if sig else ps.INK3
            axA.plot([r.ci_lo, r.ci_hi], [k, k], color=c, lw=1.1, solid_capstyle="butt")
            axA.plot(r.rho, k, "o", ms=3.2, color=c, mec="white", mew=0.4)
            axA.text(1.02, k, f"q {pfmt(r.q_bh)}", va="center", fontsize=5.6, color=ps.INK if sig else ps.INK3, transform=axA.get_yaxis_transform())
            yy.append(k); labs.append(LAB.get(r.descriptor, r.descriptor)); k += 1
    axA.axvline(0, color=ps.AXIS, lw=0.6, zorder=0); axA.set_xlim(-1, 1); axA.set_ylim(k - 0.4, -0.6)
    axA.set_yticks(yy); axA.set_yticklabels(labs, fontsize=5.8); axA.tick_params(axis="y", length=0)
    axA.set_xlabel("Spearman ρ, 95 % event-bootstrap CI"); axA.spines["left"].set_visible(False)
    axA.set_xticks(TK); axA.set_xticklabels(TL)
    f.text(0.005, 0.975, "A", fontsize=9, fontweight="bold")
    # B: every test, one strip per outcome
    for i, o in enumerate(outs):
        g = D[D.outcome == o]; s = (g.q_bh < 0.05).values; jit = rng.uniform(-0.18, 0.18, len(g))
        axB.scatter(g.rho.values[~s], i + jit[~s], s=6, color="#c8c8c8", lw=0, zorder=2)
        if s.any():
            axB.scatter(g.rho.values[s], i + jit[s], s=16, c=[ps.CORR(0.9 if v > 0 else 0.1) for v in g.rho.values[s]],
                        edgecolor=ps.INK, linewidth=0.4, zorder=3)
    axB.axvline(0, color=ps.AXIS, lw=0.6, zorder=0); axB.set_xlim(-1, 1); axB.set_ylim(len(outs) - 0.5, -0.5)
    axB.set_yticks(range(len(outs))); axB.set_yticklabels([textwrap.fill(olab(o), 24) for o in outs], fontsize=5.6); axB.tick_params(axis="y", length=0)
    axB.set_xticks(TK); axB.set_xticklabels(TL); axB.set_xlabel("Spearman ρ")
    axB.set_title(f"All {len(keep)} descriptors per outcome; outlined = BH q < 0.05", fontsize=5.8, loc="left", color=ps.INK2)
    f.text(0.575, 0.975, "B", fontsize=9, fontweight="bold")
    # C: missing descriptor values
    miss = X[keep].isna().sum(); miss = miss[miss > 0].sort_values()
    axC.barh(range(len(miss)), miss.values, color=ps.INK2, height=0.6)
    for i, v in enumerate(miss.values): axC.text(v + 0.3, i, str(int(v)), va="center", fontsize=5.6, color=ps.INK2)
    axC.set_yticks(range(len(miss))); axC.set_yticklabels([LAB[v] for v in miss.index], fontsize=5.6); axC.tick_params(axis="y", length=0)
    axC.set_xlabel(f"Fires with missing value (of {len(X)})"); axC.set_xlim(0, len(X) * 0.3)
    axC.set_title(f"Missing descriptors; the other {len(keep) - len(miss)} are complete", fontsize=5.8, loc="left", color=ps.INK2)
    f.text(0.575, 0.315, "C", fontsize=9, fontweight="bold")
    if note: f.text(0.03, 0.995, "INTERIM: " + note, ha="left", va="top", fontsize=5.6, color="#b03a2e")
    return f, D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--outcomes", action="store_true"); a = ap.parse_args()
    C = pd.read_csv(os.path.join(ps.SM, "results", "event_covariates.csv")).set_index("event_id")
    EVT = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id")
    C = C[C.index.isin(EVT.index[~EVT.holdout.astype(bool)])]     # protocol: the 2025-26 hold-out fires are never used for exploration
    order = ordered_vars(C); X = C[[v for _, v in order]].astype(float)
    T = pair_table(X, order); ps.save_data(T, "fig01_correlation_pairs")
    ps.export(fig1(X, order, T), OUTF, "Fig01_correlation_structure")
    ps.log("Fig01_correlation_structure", {"data": "08_spread_model/results/event_covariates.csv", "n_fires": len(X), "n_vars": X.shape[1], "n_pairs": len(T),
                                           "pairs_q<0.05": int((T.q_bh < 0.05).sum())})
    f, E, s = fig2(X, order, T); ps.export(f, OUTF, "Fig02_correlation_network"); ps.save_data(E, "fig02_network_edges")
    ps.log("Fig02_correlation_network", {"edges": len(E), "threshold": "|rho|>=0.5 & BH q<0.01", "strength": {k: round(v, 2) for k, v in s.items() if v > 0}})
    print(f"Fig1/2: {len(X)} fires, {X.shape[1]} descriptors, {len(T)} pairs, {(T.q_bh < 0.05).sum()} with q<0.05, network edges {len(E)}")
    if a.outcomes:
        os.environ.setdefault("SPREAD_FUEL", "le")
        with plt.rc_context():            # a2 sets its own rcParams on import; keep the Cambria house style
            import a2_covariates as a2
        ev = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id")
        Y, note = a2.outcomes(ev); n_fc = int(Y.iloc[:, 0].notna().sum())
        done = any("ALL TRAINING EVENTS DONE" in l for l in open(os.path.join(ps.ROOT, "logs", "spread_batch_final.log"), encoding="utf-8", errors="ignore"))
        # complete = the batch finished (4 fires have no 24-72 h detections and are unscorable, so n_fc < 43 is expected)
        note = (f"training batch not complete ({n_fc} of 43 fires){note}" if not done else note.strip(" ()"))
        f, R3 = fig3(X, Y, note); ps.export(f, OUTF, "Fig03_nonlinear_dependence"); ps.save_data(R3, "fig03_nonlinear_stats")
        f, D4 = fig4(X, Y, note); ps.export(f, OUTF, "Fig04_inference_summary"); ps.save_data(D4, "fig04_outcome_descriptor_tests")
        ps.log("Fig03_nonlinear_dependence", {"interim": bool(note), "note": note}); ps.log("Fig04_inference_summary", {"interim": bool(note), "tests": len(D4)})
        print("Fig3/4 done", note)
