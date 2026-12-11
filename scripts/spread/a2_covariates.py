"""A2: covariate screening and drivers of model skill (paper section 3.4; Figs S1, 6; Tables S3-S4).

1. completeness of the per-fire covariates (p6_qc_covariates.py);
2. Spearman correlation matrix (pairwise complete) over all tier A/A+ fires + collinearity screen:
   pairs with |rho| >= 0.7 and variance inflation factors; VIF pruning (drop the largest VIF until all < 5) gives the
   non-redundant set used below;
3. drivers: Spearman rho between that set and (a) forecast skill of the PINN-calibrated Rothermel, (b) its gain over
   standard Rothermel, (c) reconstruction skill, (d) the CFD-wind gain (if the ablation exists), (e) the per-fire learned
   adjustment factors of the three dominant fuels and the wind multiplier. Benjamini-Hochberg FDR within each outcome.
Training fires only (hold-out fires are never used for exploration).
Writes 08_spread_model/results/table_covariate_correlation.csv, table_collinearity.csv, table_drivers.csv,
       drivers_summary.md, fig_s1_covariate_correlation.png, fig_drivers.png
"""
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

SM = os.path.join(os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "08_spread_model")
OUT = os.path.join(SM, "results")
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
DIV = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f0a0a0", "#c0302f"])   # OKLab L matched per arm
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#c2c2c2", "font.family": "DejaVu Sans"})
LABEL = {"duration_h": "Duration (h)", "n_overpasses": "VIIRS overpasses", "n_detections": "VIIRS detections",
         "envelope_ha": "Burned envelope (ha)", "elev_mean_m": "Elevation (m)", "relief_m": "Relief p95-p5 (m)",
         "slope_mean_deg": "Mean slope (°)", "slope_p90_deg": "Slope p90 (°)", "peat_share": "Peat share",
         "cfd_speedup_mean": "CFD speed-up, mean", "cfd_speedup_cv": "CFD speed-up, CV", "ws_mean_ms": "Wind speed, mean",
         "ws_max_ms": "Wind speed, max", "wind_steadiness": "Wind steadiness", "t2m_mean_c": "Air temperature",
         "rh_min_pct": "Min. relative humidity", "emc_mean_pct": "Fuel moisture (EMC), mean", "emc_min_pct": "Fuel moisture (EMC), min",
         "rain_30d_mm": "Rain, 30 d before", "dry_days_30d": "Dry days, 30 d before", "tasmax_7d_c": "Max. temp., 7 d before",
         "month": "Month", "doy": "Day of year", "year": "Year", "share_heather": "Heather share", "share_bog": "Bog share",
         "share_semi-natural_grassland": "Semi-natural grass share", "share_improved_grassland": "Improved grass share",
         "share_bracken": "Bracken share", "share_arable": "Arable share", "share_woodland": "Woodland share",
         "share_fen_marsh_swamp": "Fen/marsh share", "share_scrub": "Scrub share", "share_non-burnable": "Non-burnable share"}
DROP = {"canopy_mean_m", "share_non-burnable"}   # canopy: unreliable on moorland (qc_summary.md); non-burnable: shares sum to 1 (reference)
PRIORITY = ["emc_mean_pct", "ws_mean_ms", "relief_m", "share_heather", "share_bog", "share_semi-natural_grassland", "share_bracken",
            "share_arable", "share_woodland", "share_improved_grassland", "peat_share", "cfd_speedup_cv", "rain_30d_mm", "tasmax_7d_c",
            "wind_steadiness", "envelope_ha", "duration_h", "doy", "year", "cfd_speedup_mean"]            # ETH canopy height is unreliable on moorland (qc_summary.md): excluded


def bh(p):
    p = np.asarray(p, float); n = np.isfinite(p).sum(); q = np.full_like(p, np.nan)
    if n == 0: return q
    i = np.where(np.isfinite(p))[0]; o = i[np.argsort(p[i])]
    r = p[o] * n / np.arange(1, n + 1); q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1); return q


def vif(X):
    Z = (X - X.mean()) / X.std(ddof=0); out = {}
    for c in Z:
        y = Z[c].values; A = np.c_[np.ones(len(Z)), Z.drop(columns=c).values]
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; r2 = 1 - res.var() / y.var()
        out[c] = 1 / max(1 - r2, 1e-9)
    return pd.Series(out)


def outcomes(ev):
    m = pd.read_json(os.path.join(SM, "pinn_le", "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d)
    note = ""
    if not (m.model == "mtt_rothermel_pinn_pooled_LOO").any():
        fi = os.path.join(SM, "pinn_le", "metrics_interim.jsonl")
        if os.path.exists(fi):
            m = pd.concat([m, pd.read_json(fi, lines=True).assign(task="forecast")]); note = " (pooled forecast from the interim run)"
    m = m.drop_duplicates(["event_id", "task", "model"], keep="last")
    s = lambda t, md: m[(m.task == t) & (m.model == md)].set_index("event_id").burned_sorensen
    Y = pd.DataFrame({"Forecast skill, PINN-calibrated": s("forecast", "mtt_rothermel_pinn_pooled_LOO"),
                      "Forecast gain over standard Rothermel": s("forecast", "mtt_rothermel_pinn_pooled_LOO") - s("forecast", "mtt_rothermel_SB"),
                      "Reconstruction skill, PINN": s("recon", "pinn_rothermel")})
    fu = os.path.join(SM, "pinn_le_uniformwind", "metrics.jsonl")
    if os.path.exists(fu):
        u = pd.read_json(fu, lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d).drop_duplicates(["event_id", "task", "model"], keep="last")
        su = lambda t, md: u[(u.task == t) & (u.model == md)].set_index("event_id").burned_sorensen
        Y["CFD-wind gain, standard Rothermel forecast"] = s("forecast", "mtt_rothermel_SB") - su("forecast", "mtt_rothermel_SB")
        Y["CFD-wind gain, PINN reconstruction"] = s("recon", "pinn_rothermel") - su("recon", "pinn_rothermel")
    # per-fire learned factors (only where the fuel covers >= 10 % of the burned envelope, else not identifiable)
    cov = pd.read_csv(os.path.join(OUT, "event_covariates.csv")).set_index("event_id")
    rec = m[(m.task == "recon") & (m.model == "pinn_rothermel")].set_index("event_id")
    for fuel, share in [("heather (dwarf shrub heath)", "share_heather"), ("semi-natural grassland", "share_semi-natural_grassland"), ("bog", "share_bog")]:
        v = rec.params.map(lambda p: np.log(json.loads(p)["adj"][fuel]))
        Y[f"log factor, {fuel.split(' (')[0]}"] = v.where(cov[share].reindex(v.index) >= 0.10)
    Y["log wind multiplier c_w"] = rec.params.map(lambda p: np.log(json.loads(p)["c_w"]))
    return Y[~Y.index.map(ev.holdout).fillna(True).astype(bool)], note


if __name__ == "__main__":
    ev = pd.read_csv(os.path.join(SM, "events", "events_spread.csv")).set_index("event_id")
    C = pd.read_csv(os.path.join(OUT, "event_covariates.csv")).set_index("event_id")
    num = [c for c in C.columns if c not in ("tier", "zone", "holdout") and c not in DROP and C[c].nunique() > 2]
    X = C[num].astype(float)

    # ---- 2. correlation matrix + collinearity
    R = X.corr(method="spearman"); R.to_csv(os.path.join(OUT, "table_covariate_correlation.csv"))
    hi = [(a, b, R.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:] if abs(R.loc[a, b]) >= 0.7]
    # physically guided selection: walk the covariates in PRIORITY order, keep one per correlated cluster (|rho| < 0.7 to
    # everything kept so far), then drop the lowest-priority covariate while any VIF >= 5. Greedy max-VIF pruning alone
    # would discard the model's own drivers (fuel moisture, wind, terrain) in favour of proxies.
    order = [c for c in PRIORITY if c in num] + [c for c in num if c not in PRIORITY]
    keep, steps = [], []
    for c in order:
        clash = [k for k in keep if abs(R.loc[c, k]) >= 0.7]
        if clash: steps.append((c, f"|rho|>=0.7 with {LABEL.get(clash[0], clash[0])}"))
        else: keep.append(c)
    Xi = X.fillna(X.median())
    while True:
        v = vif(Xi[keep])
        if v.max() < 5: break
        worst = [c for c in keep if v[c] >= 5][-1]; steps.append((worst, f"VIF {v[worst]:.1f}")); keep.remove(worst)
    vf = vif(Xi[keep])
    pd.DataFrame({"covariate": num, "missing_fires": [int(X[c].isna().sum()) for c in num],
                  "retained": [c in keep for c in num], "vif_final": [round(float(vf[c]), 2) if c in keep else np.nan for c in num],
                  "dropped_because": [dict(steps).get(c) for c in num]}).to_csv(os.path.join(OUT, "table_collinearity.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=300)
    lab = [LABEL.get(c, c) for c in num]; M = R.values.copy(); M[np.triu_indices_from(M)] = np.nan
    im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1)
    for i in range(len(num)):
        for j in range(i):
            if abs(M[i, j]) >= 0.7: ax.text(j, i, f"{M[i, j]:.1f}".replace("0.", "."), ha="center", va="center", fontsize=5,
                                            color="#ffffff" if abs(M[i, j]) > 0.8 else INK)
    ax.set_xticks(range(len(num))); ax.set_yticks(range(len(num)))
    ax.set_xticklabels(lab, rotation=90, fontsize=6); ax.set_yticklabels([("● " if c in keep else "") + l for c, l in zip(num, lab)], fontsize=6)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02); cb.set_label("Spearman ρ"); cb.outline.set_visible(False)
    ax.set_title(f"Fire covariates: Spearman correlation (n = {len(X)} fires). Labels where |ρ| ≥ 0.7; ● = retained (one per correlated cluster, VIF < 5)",
                 fontsize=7, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_s1_covariate_correlation.png")); plt.close(fig)

    # ---- 3. drivers of skill and of the learned factors (training fires)
    Y, note = outcomes(ev); rows = []
    for y in Y:
        ps = []
        for x in keep:
            d = pd.concat([Y[y], X[x]], axis=1).dropna()
            if len(d) < 8: continue
            r, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1]); z = np.arctanh(np.clip(r, -0.999, 0.999)); se = 1.06 / np.sqrt(max(len(d) - 3, 1))
            rows.append({"outcome": y, "covariate": x, "n": len(d), "rho": r, "ci_lo": np.tanh(z - 1.96 * se), "ci_hi": np.tanh(z + 1.96 * se), "p": p})
    D = pd.DataFrame(rows)
    if len(D):
        D["q_fdr"] = D.groupby("outcome").p.transform(lambda p: pd.Series(bh(p.values), index=p.index))
        D.to_csv(os.path.join(OUT, "table_drivers.csv"), index=False)
        P = D.pivot(index="outcome", columns="covariate", values="rho").reindex(index=[y for y in Y.columns if y in set(D.outcome)], columns=keep)
        Qm = D.pivot(index="outcome", columns="covariate", values="q_fdr").reindex(index=P.index, columns=keep)
        fig, ax = plt.subplots(figsize=(7.2, 0.35 * len(P) + 1.8), dpi=300)
        im = ax.imshow(P.values, cmap=DIV, vmin=-0.8, vmax=0.8, aspect="auto")
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                if np.isfinite(Qm.values[i, j]) and Qm.values[i, j] < 0.10:
                    ax.text(j, i, f"{P.values[i, j]:.2f}".replace("0.", ".") + ("**" if Qm.values[i, j] < 0.05 else "*"),
                            ha="center", va="center", fontsize=5.5, color="#ffffff" if abs(P.values[i, j]) > 0.6 else INK)
        ax.set_xticks(range(len(keep))); ax.set_xticklabels([LABEL.get(c, c) for c in keep], rotation=90, fontsize=6)
        ax.set_yticks(range(len(P))); ax.set_yticklabels([f"{y} (n = {int(D[D.outcome == y].n.max())})" for y in P.index], fontsize=6)
        for s in ax.spines.values(): s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01); cb.set_label("Spearman ρ"); cb.outline.set_visible(False)
        ax.set_title("What explains skill and the learned UK factors? Values shown where FDR q < 0.10 (* < 0.10, ** < 0.05)" + note,
                     fontsize=7, color=INK, loc="left")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_drivers.png")); plt.close(fig)

    # ---- summary
    L = ["# Covariate screening and drivers (training fires)" + note, "",
         f"Covariates: {len(num)} (canopy height excluded as unreliable on moorland). Fires: {len(X)} (all tier A/A+).", "",
         "## Highly correlated pairs (|Spearman ρ| ≥ 0.7)", ""]
    L += [f"- {LABEL.get(a, a)} ~ {LABEL.get(b, b)}: ρ = {r:+.2f}" for a, b, r in sorted(hi, key=lambda t: -abs(t[2]))] or ["- none"]
    L += ["", "## Selection (priority order, one per correlated cluster, then VIF < 5)", "",
          *[f"- dropped {LABEL.get(c, c)}: {why}" for c, why in steps], "",
          f"Retained ({len(keep)}): {', '.join(LABEL.get(c, c) for c in keep)}; max VIF {vf.max():.1f}.", "",
          "## Associations with FDR q < 0.10", "", "| Outcome | Covariate | n | ρ [95 % CI] | q |", "|---|---|---|---|---|"]
    if len(D):
        for r in D[D.q_fdr < 0.10].sort_values(["outcome", "q_fdr"]).itertuples():
            L.append(f"| {r.outcome} | {LABEL.get(r.covariate, r.covariate)} | {r.n} | {r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | {r.q_fdr:.3f} |")
    # ---- pre-specified RQ2 hypothesis (not part of the exploratory screen): the CFD-wind gain grows with terrain
    #      complexity. One-sided Spearman test (rho > 0) against relief and against the CFD speed-up CV.
    H = [c for c in Y if c.startswith("CFD-wind gain")]
    if H:
        L += ["", "## Pre-specified RQ2 test: CFD-wind gain increases with terrain complexity (one-sided Spearman)", "",
              "| Outcome | Terrain measure | n | ρ | one-sided p |", "|---|---|---|---|---|"]
        for y in H:
            for x in ("relief_m", "cfd_speedup_cv"):
                d = pd.concat([Y[y], X[x]], axis=1).dropna()
                if len(d) >= 8:
                    r = spearmanr(d.iloc[:, 0], d.iloc[:, 1], alternative="greater")
                    L.append(f"| {y} | {LABEL[x]} | {len(d)} | {r.statistic:+.2f} | {r.pvalue:.3g} |")
    open(os.path.join(OUT, "drivers_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
