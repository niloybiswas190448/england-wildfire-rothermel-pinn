"""Fig 19 (main, RQ2 check): does terrain-resolved wind beat uniform ERA5-Land wind at real anemometers?
Station-centred mass-consistent solves (scripts/spread/v1_midas_wind.py, same solver as the spread model) against MIDAS Open
hourly 10 m wind, in the ERA5-Land fire-weather windows of the training period (2012-2024; hold-out years never used).
Unit of inference = station: per-station error statistics, paired CFD - ERA5 differences across stations, Wilcoxon signed-rank,
station-bootstrap CI of the median difference, BH-FDR over all tests in panel D.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon, spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess
import pubstyle as ps

WV = os.path.join(ps.SM, "results", "wind_verification")
MIN_H, MIN_DIR, WS_DIR, NB = 100, 30, 2.0, 2000          # hours per station; direction only when observed speed >= 2 m/s
ZC = {"upland": ("#56804a", "^"), "lowland": ("#a8976a", "o")}
MET = [("d_rmse", "Speed RMSE\n(m s$^{-1}$)"), ("d_absbias", "|Speed bias|\n(m s$^{-1}$)"), ("d_dir", "Direction error\n(°)")]
rng = np.random.default_rng(0)


def ang(a, b): return np.abs((a - b + 180) % 360 - 180)


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p); n = ok.sum()
    o = np.argsort(p[ok]); r = (p[ok][o] * n / np.arange(1, n + 1))[::-1]
    qq = np.empty(n); qq[o] = np.minimum(np.minimum.accumulate(r)[::-1], 1); q[ok] = qq
    return q


def metrics():
    P = pd.read_parquet(os.path.join(WV, "hourly_pairs.parquet")); B = pd.read_csv(os.path.join(WV, "station_basis.csv"))
    rows = []
    for sid, g in P.groupby("src_id"):
        if len(g) < MIN_H: continue
        d = g[(g.obs_ws >= WS_DIR) & g.obs_dir.between(1, 360)]
        r = {"src_id": sid, "n_hours": len(g), "n_dir": len(d), "obs_mean_ms": g.obs_ws.mean()}
        for m in ("era", "cfd"):
            e = g[f"{m}_ws"] - g.obs_ws
            r[f"bias_{m}"] = e.mean(); r[f"rmse_{m}"] = float(np.sqrt((e ** 2).mean()))
            r[f"dir_{m}"] = float(ang(d[f"{m}_dir"], d.obs_dir).mean()) if len(d) >= MIN_DIR else np.nan
        rows.append(r)
    M = pd.DataFrame(rows).merge(B, on="src_id")
    M["zone"] = np.where(M.height_m >= 250, "upland", "lowland")      # the 250 m rule used for the fires (build_england_events.py)
    M["d_rmse"] = M.rmse_cfd - M.rmse_era; M["d_absbias"] = M.bias_cfd.abs() - M.bias_era.abs(); M["d_dir"] = M.dir_cfd - M.dir_era
    M["speedup_mean"] = 0.5 * (np.hypot(M.Se_u, M.Se_v) + np.hypot(M.Sn_u, M.Sn_v))
    return M, len(P)


def summary(M):
    rows = []
    for grp, g in [("All", M), ("Upland", M[M.zone == "upland"]), ("Lowland", M[M.zone == "lowland"])]:
        for k, lab in MET:
            x = g[k].dropna().values
            r = {"group": grp, "metric": k, "n_stations": len(x)}
            if len(x) >= 6:
                bs = np.median(x[rng.integers(0, len(x), (NB, len(x)))], axis=1)
                r.update(median=float(np.median(x)), ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                         p_wilcoxon=float(wilcoxon(x).pvalue), frac_cfd_better=float((x < 0).mean()))
            rows.append(r)
    S = pd.DataFrame(rows); S["q_bh"] = bh(S.get("p_wilcoxon", pd.Series(np.nan, index=S.index)).values)
    return S


def main():
    M, n_pairs = metrics(); S = summary(M)
    ps.save_data(M.drop(columns=[c for c in ("file",) if c in M]), "fig19_wind_verification"); ps.save_data(S, "fig19_wind_summary")
    f = ps.fig(ps.DOUBLE, 150 * ps.MM)
    gs = f.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 0.82], hspace=0.42, wspace=0.32)

    # A: example terrain response at the upland station with the largest relief
    import v1_midas_wind as v1
    up = M[M.zone == "upland"]; s = (up if len(up) else M).sort_values("relief_m").iloc[-1]
    F = np.load(os.path.join(WV, "speedup_fields.npz"))[str(int(s.src_id))].astype(float)
    dem = v1.dem_domain(s.x, s.y); H = v1.HALF; ext = [-H, H, -H, H]
    ax = f.add_subplot(gs[0, 0])
    ax.imshow(ps.hillshade(dem), cmap="gray", extent=ext, vmin=0, vmax=1, interpolation="bilinear")
    im = ax.imshow(F, cmap=ps.WINDDIV, norm=TwoSlopeNorm(1.0, 0.6, 1.4), extent=ext, alpha=0.78, interpolation="bilinear")
    xx = np.linspace(-H, H, dem.shape[1]); yy = np.linspace(H, -H, dem.shape[0])
    ax.contour(xx, yy, dem, levels=np.arange(0, 1000, 50), colors=ps.INK, linewidths=0.25, alpha=0.55)
    ax.plot(0, 0, marker="*", ms=8, mfc="white", mec=ps.INK, mew=0.7, zorder=10)
    ps.clean_map(ax); ax.set_xlim(-H, H); ax.set_ylim(-H, H); ps.scale_bar(ax, 2000); ps.north_arrow(ax)
    ax.annotate("", xy=(0.17, 0.52), xytext=(0.03, 0.52), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color=ps.INK, mutation_scale=9), zorder=20)
    ax.text(0.03, 0.555, "westerly", transform=ax.transAxes, fontsize=6, zorder=20)
    nm = str(s["name"]).replace("-", " ").title()
    ax.set_title(f"{nm} ({s.height_m:.0f} m): terrain response", loc="left", fontsize=7.2)
    cb = f.colorbar(im, ax=ax, fraction=0.045, pad=0.02, ticks=[0.6, 0.8, 1.0, 1.2, 1.4])
    cb.set_label("10 m wind speed / inflow speed", fontsize=6.3); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6)
    ps.panel(ax, "A")

    # B: per-station speed RMSE, uniform ERA5-Land vs terrain-resolved
    ax = f.add_subplot(gs[0, 1])
    for z, (c, mk) in ZC.items():
        g = M[M.zone == z]
        ax.scatter(g.rmse_era, g.rmse_cfd, s=16 if z == "upland" else 11, c=c, marker=mk, edgecolors=ps.INK if z == "upland" else "white",
                   linewidths=0.4, zorder=3 if z == "upland" else 2, label=f"{z.capitalize()} stations (n = {len(g)})")
    lo, hi = np.nanmin(M[["rmse_era", "rmse_cfd"]].values) * 0.85, np.nanmax(M[["rmse_era", "rmse_cfd"]].values) * 1.15
    ax.plot([lo, hi], [lo, hi], color=ps.INK3, lw=0.7, ls="--", zorder=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    for a_ in (ax.xaxis, ax.yaxis): a_.set_major_locator(plt.FixedLocator([1, 2, 4, 8])); a_.set_major_formatter(plt.FixedFormatter(["1", "2", "4", "8"])); a_.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("RMSE, uniform ERA5-Land wind (m s$^{-1}$; log)"); ax.set_ylabel("RMSE, terrain-resolved wind (m s$^{-1}$; log)")
    nb = int((M.d_rmse < 0).sum())
    ax.text(0.97, 0.05, f"below the line (terrain wind better):\n{nb} of {len(M)} stations", transform=ax.transAxes, ha="right", fontsize=6, color=ps.INK2)
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    ps.panel(ax, "B")

    # C: where does the terrain wind help? change in RMSE vs topographic position of the anemometer
    ax = f.add_subplot(gs[1, 0])
    ax.axhline(0, color=ps.INK3, lw=0.6, zorder=1)
    for z, (c, mk) in ZC.items():
        g = M[M.zone == z]
        ax.scatter(g.tpi_2km_m, g.d_rmse, s=16 if z == "upland" else 11, c=c, marker=mk, edgecolors=ps.INK if z == "upland" else "white",
                   linewidths=0.4, zorder=3 if z == "upland" else 2)
    ok = M[["tpi_2km_m", "d_rmse"]].dropna()
    if len(ok) >= 10:
        L = lowess(ok.d_rmse, ok.tpi_2km_m, frac=0.6); ax.plot(L[:, 0], L[:, 1], color=ps.INK, lw=1.0, zorder=4)
        rho = spearmanr(ok.tpi_2km_m, ok.d_rmse).statistic
        perm = np.array([spearmanr(ok.tpi_2km_m, rng.permutation(ok.d_rmse.values)).statistic for _ in range(999)])
        pp = (1 + (np.abs(perm) >= abs(rho)).sum()) / 1000
        ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f} (permutation p = {pp:.2f})".replace("= -", "= −"), transform=ax.transAxes, fontsize=6, va="top")
        S.attrs["rho_tpi"], S.attrs["p_tpi"] = rho, pp
    ax.set_xlabel("Anemometer height above mean terrain within 2 km (m)")
    ax.set_ylabel("Δ RMSE, terrain − uniform (m s$^{-1}$)")
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.18 * (y1 - y0))
    ax.text(0.03, 0.04, "below 0: terrain wind better", transform=ax.transAxes, ha="left", fontsize=6, color=ps.INK2)
    ps.panel(ax, "C")

    # D: paired station-level differences with bootstrap CIs and BH-adjusted q
    sub = gs[1, 1].subgridspec(1, 3, wspace=0.12)
    gy = {"All": 2, "Upland": 1, "Lowland": 0}; gc = {"All": ps.INK, "Upland": ZC["upland"][0], "Lowland": ZC["lowland"][0]}
    for k, (key, lab) in enumerate(MET):
        ax = f.add_subplot(sub[0, k]); ax.axvline(0, color=ps.INK3, lw=0.6)
        for r in S[S.metric == key].itertuples():
            if not np.isfinite(getattr(r, "median", np.nan)): continue
            y = gy[r.group]
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=gc[r.group], lw=1.2, solid_capstyle="round")
            ax.plot(r.median, y, "o", ms=4.2, color=gc[r.group], mec="white", mew=0.5)
            ax.text(0.02, y + 0.3, f"q = {r.q_bh:.2g}" if r.q_bh >= 0.001 else "q < 0.001", transform=ax.get_yaxis_transform(),
                    ha="left", fontsize=5.4, color=ps.INK2)
        ax.set_ylim(-0.6, 2.75); ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([f"{g}\n(n = {int(S[(S.metric == key) & (S.group == g)].n_stations.iloc[0])})" for g in gy] if k == 0 else [])
        ax.tick_params(axis="y", length=0); ax.set_xlabel(lab, fontsize=6.3)
        ax.spines["left"].set_visible(False)
        if k == 0:
            ps.panel(ax, "D", x=-0.55)
            ax.text(0.0, 1.04, "Median paired difference, terrain − uniform (95 % station-bootstrap CI)", transform=ax.transAxes, fontsize=6.3, color=ps.INK)
    f.text(0.01, -0.005, f"Hourly MIDAS Open 10 m wind vs ERA5-Land u10/v10 at the nearest land cell (uniform) and the same wind times the mass-consistent "
           f"terrain response at the anemometer (90 m columns, z0 = 0.03 m).\nERA5-Land fire-weather windows 2012–2024; {len(M)} stations with ≥ {MIN_H} h, "
           f"{n_pairs:,} station-hours. Direction scored when the observed speed is ≥ {WS_DIR:g} m s⁻¹.", fontsize=5.6, color=ps.INK2, va="top")
    S.to_csv(os.path.join(ps.PF, "FIGURE_DATA", "fig19_wind_summary.csv"), index=False)
    return f, M, S


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ps.ROOT, "scripts", "spread"))
    f, M, S = main()
    ps.export(f, "04_Model_Performance", "Fig19_wind_verification")
    ps.log("Fig19_wind_verification", {"source": "08_spread_model/results/wind_verification (v1_midas_wind.py)", "n_stations": len(M),
                                       "rho_tpi": S.attrs.get("rho_tpi"), "p_tpi": S.attrs.get("p_tpi")})
    print(S.round(3).to_string()); print("rho_tpi", S.attrs.get("rho_tpi"), "p", S.attrs.get("p_tpi"))
