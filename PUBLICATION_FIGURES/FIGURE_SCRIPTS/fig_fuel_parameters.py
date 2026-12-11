"""Fig 20 (main, RQ3) + Table 4: spread-rate parameters for England's fuels learned by the Rothermel-PINN.
Per-fire PINN estimates (training fires only) and the pooled estimate used by the forecast model, with 95 % event-bootstrap CIs.
Pooling and bootstrap are those of m5_pooled_forecast.py (imported, not re-implemented); if its final output
(pooled_parameters_all.json) exists, the recomputed values are checked against it.
adj: multiplier on the Scott & Burgan rate of spread of the class; c_w, c_s: multipliers on the Rothermel wind and slope factors.
1 = standard Rothermel. A class is flagged weakly constrained when fewer than 3 fires burned >= 1 ha of it (prior dominates).
"""
import os, sys, json
os.environ["SPREAD_FUEL"] = "le"; os.environ.pop("SPREAD_WIND", None)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import pubstyle as ps
sys.path.insert(0, os.path.join(ps.ROOT, "scripts", "spread"))
import m5_pooled_forecast as m5
from spread_common import FUEL_SCHEMES, FUEL_NAMES, NFUEL

NB, MIN_HA, MIN_FIRES = 1000, 1.0, 3


def estimates():
    m = pd.read_json(os.path.join(m5.P_DIR, "metrics.jsonl"), lines=True).pipe(lambda d: d[d.seed.fillna(0) == 0] if "seed" in d else d)
    ev = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id")
    rec = m[(m.task == "recon") & (m.model == "pinn_rothermel")].drop_duplicates("event_id", keep="last")
    rec = rec[~rec.event_id.map(ev.holdout)]
    rows = {r.event_id: (json.loads(r.params), m5.event_weights(r.event_id)) for r in rec.itertuples()}
    allp = m5.pool(list(rows.values()))
    rng = np.random.default_rng(0); ids = list(rows)
    bs = [m5.pool([rows[i] for i in rng.choice(ids, len(ids), replace=True)]) for _ in range(NB)]   # same procedure and seed as m5
    final = os.path.join(m5.P_DIR, "pooled_parameters_all.json")
    if os.path.exists(final):
        J = json.load(open(final))
        assert J["n_events"] == len(rows) and np.isclose(J["pooled"]["c_w"], allp["c_w"]), "recomputed pooling differs from m5 output"
    return rows, allp, bs, os.path.exists(final), ev


def main():
    rows, allp, bs, is_final, ev = estimates(); n = len(rows)
    fm = FUEL_SCHEMES["le"]["fm"]
    T = []
    for k in range(1, NFUEL):
        nm = FUEL_NAMES[k]; ha = np.array([wt[k] for _, wt in rows.values()])
        b = [x["adj"][nm] for x in bs]
        T.append({"class": k, "fuel": nm, "sb_model": fm[k], "n_fires_ge1ha": int((ha >= MIN_HA).sum()), "burned_ha": float(ha.sum()),
                  "adj": allp["adj"][nm], "ci_lo": float(np.percentile(b, 2.5)), "ci_hi": float(np.percentile(b, 97.5))})
    T = pd.DataFrame(T); T["weak"] = T.n_fires_ge1ha < MIN_FIRES; tot_ha = float(T.burned_ha.sum())
    for key in ("c_w", "c_s"):
        b = [x[key] for x in bs]
        T = pd.concat([T, pd.DataFrame([{"class": np.nan, "fuel": key, "sb_model": "", "n_fires_ge1ha": n, "burned_ha": tot_ha,
                                         "adj": allp[key], "ci_lo": float(np.percentile(b, 2.5)), "ci_hi": float(np.percentile(b, 97.5)), "weak": False}])])
    T["status"] = "final" if is_final else "INTERIM"
    ps.save_data(T, "fig20_fuel_parameters")
    pf = pd.DataFrame([{"event_id": e, "fuel": nm, "value": p["adj"][nm] if nm in p["adj"] else p[nm], "burned_ha": wt[k] if k else sum(wt.values())}
                       for e, (p, wt) in rows.items() for k, nm in [(k, FUEL_NAMES[k]) for k in range(1, NFUEL)] + [(0, "c_w"), (0, "c_s")]])
    ps.save_data(pf, "fig20_per_fire_parameters")

    F = T[T["class"].notna()].sort_values("burned_ha", ascending=True).reset_index(drop=True)
    f = ps.fig(ps.DOUBLE, 92 * ps.MM)
    gs = f.add_gridspec(1, 2, width_ratios=[2.25, 0.95], wspace=0.42, left=0.215, right=0.895, top=0.88, bottom=0.17)
    ax = f.add_subplot(gs[0, 0]); ax.set_xscale("log"); ax.axvline(1, color=ps.INK3, lw=0.7, ls="--", zorder=1)
    smax = max(wt[k] for _, wt in rows.values() for k in range(1, NFUEL))
    for y, r in F.iterrows():
        k = int(r["class"]); col = ps.FUEL[k][1]
        v = np.array([p["adj"][r.fuel] for p, wt in rows.values() if wt[k] >= MIN_HA]); w = np.array([wt[k] for _, wt in rows.values() if wt[k] >= MIN_HA])
        jit = (np.random.default_rng(k).random(len(v)) - 0.5) * 0.34
        ax.scatter(v, y + jit, s=4 + 40 * np.sqrt(w / smax), c=col, edgecolors=ps.INK2, linewidths=0.3, alpha=0.75, zorder=2)
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=ps.INK, lw=1.3, solid_capstyle="round", zorder=3)
        ax.plot(r.adj, y, "D", ms=5, mfc="white" if r.weak else ps.INK, mec=ps.INK, mew=0.8, zorder=4)
        ax.text(1.005, y, f"{r.n_fires_ge1ha:>2d} fires · {r.burned_ha:,.0f} ha", transform=ax.get_yaxis_transform(), fontsize=5.8,
                va="center", color=ps.INK3 if r.weak else ps.INK2)
    ax.set_yticks(range(len(F))); ax.set_yticklabels([f"{r.fuel[0].upper() + r.fuel[1:]} ({r.sb_model})" for _, r in F.iterrows()])
    for t, (_, r) in zip(ax.get_yticklabels(), F.iterrows()): t.set_color(ps.INK3 if r.weak else ps.INK)
    ax.tick_params(axis="y", length=0); ax.set_ylim(-0.6, len(F) - 0.4)
    ax.set_xlabel("Fuel factor adj (× Scott & Burgan rate of spread; log scale)")
    ax.set_xlim(0.14, 8); ax.set_xticks([0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ps.panel(ax, "A", x=-0.36)
    ax.set_title("Fuel classes (Living England → Scott & Burgan model)", loc="left", fontsize=7.2, x=-0.33)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    ax2 = f.add_subplot(gs[0, 1]); ax2.set_xscale("log"); ax2.axvline(1, color=ps.INK3, lw=0.7, ls="--", zorder=1)
    tot = np.array([sum(wt.values()) for _, wt in rows.values()])
    for y, key, lab in [(1, "c_w", "Wind factor c$_w$"), (0, "c_s", "Slope factor c$_s$")]:
        v = np.array([p[key] for p, _ in rows.values()]); r = T[T.fuel == key].iloc[0]
        jit = (np.random.default_rng(y).random(len(v)) - 0.5) * 0.34
        ax2.scatter(v, y + jit, s=4 + 40 * np.sqrt(tot / tot.max()), c=ps.MODEL["pinn_rothermel"][1], edgecolors=ps.INK2, linewidths=0.3, alpha=0.75, zorder=2)
        ax2.plot([r.ci_lo, r.ci_hi], [y, y], color=ps.INK, lw=1.3, solid_capstyle="round", zorder=3)
        ax2.plot(r.adj, y, "D", ms=5, mfc=ps.INK, mec=ps.INK, zorder=4)
        ax2.text(r.adj, y + 0.3, f"{r.adj:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]", ha="center", fontsize=5.8, color=ps.INK, bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)
    ax2.set_yticks([1, 0]); ax2.set_yticklabels(["Wind factor c$_w$", "Slope factor c$_s$"]); ax2.tick_params(axis="y", length=0)
    ax2.set_ylim(-0.6, 1.75); ax2.set_xlabel("Multiplier (1 = standard Rothermel; log)")
    ax2.set_xticks([0.2, 0.5, 1, 2]); ax2.set_xticklabels(["0.2", "0.5", "1", "2"]); ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.yaxis.tick_right(); ax2.spines["right"].set_visible(True); ax2.spines["left"].set_visible(False)
    ps.panel(ax2, "B", x=0.0)
    hs = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc="#bbbbbb", mec=ps.INK2, mew=0.3, label="One fire (size ∝ √ area burned)"),
          plt.Line2D([], [], ls="-", marker="D", ms=4.5, color=ps.INK, label="Pooled estimate, 95 % event-bootstrap CI"),
          plt.Line2D([], [], ls="", marker="D", ms=4.5, mfc="white", mec=ps.INK, label=f"Weakly constrained (< {MIN_FIRES} fires ≥ {MIN_HA:g} ha)")]
    hs = hs if F.weak.any() else hs[:2]
    f.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), handletextpad=0.4, columnspacing=1.6)
    if not is_final:
        f.text(0.995, 1.0, f"INTERIM: {n} of 43 training fires", ha="right", va="bottom", fontsize=6, color="#b0413e")
    return f, T, n


if __name__ == "__main__":
    f, T, n = main()
    ps.export(f, "04_Model_Performance", "Fig20_fuel_parameters")
    ps.log("Fig20_fuel_parameters", {"source": "pinn_le/metrics.jsonl (recon pinn_rothermel, training fires) + m5_pooled_forecast.pool/event_weights",
                                     "n_fires": n, "bootstrap": NB, "status": T.status.iloc[0]})
    print(T.round(3).to_string())
