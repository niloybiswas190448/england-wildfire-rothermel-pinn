"""Fig 8 spread progression and Fig 9 spatial forecast errors for the representative fires
(rule-based selection in scripts/spread/a4_generalisation.py -> results/generalisation/representative_fires.json).
Fig 8: per fire  (i) fuel classes + ignition footprints + independent perimeter, (ii) observed progression = earliest
       VIIRS detection time per 30 m cell, (iii) Rothermel-PINN reconstructed arrival time with 6 h isochrones.
Fig 9: per fire  forecast error classes at fire end (hit / miss / false alarm vs the independent perimeter) for standard
       Rothermel and the PINN-calibrated (leave-one-fire-out pooled) forecast, and the signed boundary displacement
       (distance from each observed-boundary cell to the predicted boundary; + = over-prediction) as an ECDF.
"""
import os, sys, json
import numpy as np, pandas as pd, rasterio, geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.ndimage import distance_transform_edt, binary_erosion
import pubstyle as ps

os.environ.setdefault("SPREAD_FUEL", "le"); sys.path.insert(0, os.path.join(ps.ROOT, r"scripts\spread"))
with plt.rc_context():
    from spread_common import Event, fuel_raster, footprint_raster, split
GEN = os.path.join(ps.SM, "results", "generalisation")


def reps():
    return json.load(open(os.path.join(GEN, "representative_fires.json")))["fires"]


def arrival(path):
    with rasterio.open(path) as s: return s.read(1)


def crop_box(ev, masks, pad=12):
    m = np.zeros(ev.shape, bool)
    for a in masks: m |= a
    jj, ii = np.where(m)
    j0, j1 = max(jj.min() - pad, 0), min(jj.max() + pad, ev.shape[0] - 1); i0, i1 = max(ii.min() - pad, 0), min(ii.max() + pad, ev.shape[1] - 1)
    h, w = j1 - j0, i1 - i0; s = max(h, w)                                      # square window
    j0 = max(0, min(j0 - (s - h) // 2, ev.shape[0] - 1 - s)); i0 = max(0, min(i0 - (s - w) // 2, ev.shape[1] - 1 - s))
    return slice(j0, j0 + s + 1), slice(i0, i0 + s + 1)


def extent(ev, sl):
    return (ev.x0 + sl[1].start * 30, ev.x0 + sl[1].stop * 30, ev.y1 - sl[0].stop * 30, ev.y1 - sl[0].start * 30)


def cgrid(ext, shape):
    """Cell-centre coordinates for contour(): row 0 is the NORTH edge (same orientation as imshow with this extent)."""
    x = ext[0] + (np.arange(shape[1]) + 0.5) * 30; y = ext[3] - (np.arange(shape[0]) + 0.5) * 30; return np.meshgrid(x, y)


def letter(ax, L):
    ax.text(0.02, 0.975, L, transform=ax.transAxes, va="top", ha="left", fontsize=8, fontweight="bold", zorder=30,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.75))


def perim(ax, ev, **kw):
    if ev.perimeter is not None:
        gpd.GeoSeries([ev.perimeter], crs=27700).boundary.plot(ax=ax, color=kw.get("color", ps.INK), lw=kw.get("lw", 0.7), zorder=8)


def small_scale(ax, ext):
    w = ext[1] - ext[0]; L = [250, 500, 1000, 2000, 5000][int(np.searchsorted([1500, 3000, 6000, 12000], w))]
    ps.scale_bar(ax, L, label=f"{L / 1000:g} km" if L >= 1000 else f"{L} m", loc=(0.06, 0.06), height_frac=0.018, gap=3.2, halo=True)


def fig08(ids):
    f, axs = plt.subplots(len(ids), 3, figsize=(ps.DOUBLE, ps.DOUBLE * 0.33 * len(ids) + 0.35), squeeze=False,
                          gridspec_kw=dict(wspace=0.04, hspace=0.12, left=0.06, right=0.93, top=0.95, bottom=0.04))
    info = []
    for r, eid in enumerate(ids):
        ev = Event(eid); FP = footprint_raster(ev, ev.det); T = arrival(os.path.join(ps.SM, "pinn_le", f"event_{eid}_recon_pinn_rothermel_s0_arrival_h.tif"))
        sl = crop_box(ev, [FP < np.inf]); ext = extent(ev, sl); fu = fuel_raster(eid)[sl]
        tmax = float(np.ceil(np.nanmax(np.where(FP < np.inf, FP, np.nan)) / 6) * 6 + 6); norm = Normalize(0, tmax)
        ax = axs[r, 0]; ax.imshow(fu, extent=ext, cmap=ps.FUEL_CMAP, vmin=-0.5, vmax=10.5, interpolation="nearest")
        first = ev.det[~np.isfinite(ev.det.t_prev)]; ig = footprint_raster(ev, first)[sl] < np.inf
        X, Y = cgrid(ext, ig.shape)
        ax.contour(X, Y, ig.astype(float), levels=[0.5], colors=["white"], linewidths=1.6)
        ax.contour(X, Y, ig.astype(float), levels=[0.5], colors=[ps.INK], linewidths=0.6)
        perim(ax, ev, color="white", lw=1.4); perim(ax, ev)
        ax = axs[r, 1]; ax.imshow(np.ma.masked_invalid(np.where(FP[sl] < np.inf, FP[sl], np.nan)), extent=ext, cmap=ps.ARRIVAL, norm=norm, interpolation="nearest")
        perim(ax, ev)
        ax = axs[r, 2]; Tc = np.where(T[sl] <= tmax, T[sl], np.nan)
        im = ax.imshow(np.ma.masked_invalid(Tc), extent=ext, cmap=ps.ARRIVAL, norm=norm, interpolation="nearest")
        step = 6 if tmax <= 72 else 12 if tmax <= 144 else 24; lv = np.arange(step, tmax, step)
        ax.text(0.98, -0.015, f"isochrones every {step} h", transform=ax.transAxes, ha="right", va="top", fontsize=5.3, color=ps.INK2)
        if len(lv): ax.contour(*cgrid(ext, Tc.shape), np.ma.masked_invalid(Tc), levels=lv, colors=[ps.INK], linewidths=0.35)
        perim(ax, ev)
        cax = ax.inset_axes([1.03, 0.08, 0.04, 0.84]); cb = f.colorbar(im, cax=cax); cb.outline.set_visible(False)
        cb.set_label("Hours since first detection", fontsize=5.6); cb.ax.tick_params(labelsize=5.4)
        e = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id").loc[eid]
        axs[r, 0].text(-0.06, 0.5, f"Fire {eid}\n{e.zone}, {pd.Timestamp(e.start):%b %Y}\n{e.hull_area_ha:,.0f} ha envelope", transform=axs[r, 0].transAxes,
                       rotation=90, ha="right", va="center", fontsize=6)
        for c in range(3): ps.clean_map(axs[r, c]); axs[r, c].set_xlim(ext[0], ext[1]); axs[r, c].set_ylim(ext[2], ext[3])
        small_scale(axs[r, 0], ext)
        for c, L in enumerate("ABC"): letter(axs[r, c], f"{L}{r + 1}")
        info.append({"event_id": eid, "n_detections": len(ev.det), "n_overpasses": int(ev.det.t_h.nunique()), "t_max_h": tmax})
    for c, t in enumerate(["Fuel class, ignition footprints (white-edged) and perimeter", "Observed: earliest VIIRS detection per 30 m cell",
                           "Rothermel-PINN reconstruction: arrival time and isochrones"]):
        axs[0, c].set_title(t, fontsize=6.3, pad=3)
    used = sorted(set(np.unique(np.concatenate([fuel_raster(e).ravel() for e in ids])).astype(int)) - {255})
    f.legend(handles=[Patch(color=ps.FUEL[k][1], label=ps.FUEL[k][0]) for k in used if k in ps.FUEL] + [Line2D([], [], color=ps.INK, lw=0.8, label="Independent perimeter")],
             loc="lower center", ncol=7, fontsize=5.3, frameon=False, bbox_to_anchor=(0.5, -0.005), handlelength=1.0)
    return f, pd.DataFrame(info)


def classes(pred, obs):
    c = np.zeros(pred.shape, np.uint8); c[pred & obs] = 1; c[obs & ~pred] = 2; c[pred & ~obs] = 3; return c


def displacement(pred, obs):
    """Signed distance (m) from each observed-boundary cell to the predicted boundary: + inside predicted (over-prediction)."""
    edge = obs & ~binary_erosion(obs)
    sd = np.where(pred, distance_transform_edt(pred), -distance_transform_edt(~pred)) * 30.0
    return sd[edge]


def fig09(ids):
    CM = ListedColormap(["#ffffff", ps.ERRCLS["Correctly predicted burned"], ps.ERRCLS["Missed (observed only)"], ps.ERRCLS["False alarm (predicted only)"]])
    f, A4 = plt.subplots(len(ids), 4, figsize=(ps.DOUBLE, ps.DOUBLE * 0.33 * len(ids) + 0.35), squeeze=False,
                         gridspec_kw=dict(wspace=0.06, hspace=0.30, left=0.06, right=0.985, top=0.95, bottom=0.10, width_ratios=[1, 1, 0.22, 0.95]))
    for a in A4[:, 2]: a.axis("off")
    axs = A4[:, [0, 1, 3]]; rows = []
    for r, eid in enumerate(ids):
        ev = Event(eid); GX, GY = ev.grid_km()
        from shapely import contains_xy
        obs = contains_xy(ev.perimeter, GX * 1000 + ev.cx, GY * 1000 + ev.cy) if ev.perimeter is not None else footprint_raster(ev, ev.det) <= ev.t_end
        tr, _ = split(ev, "forecast", 24.0); seed = footprint_raster(ev, tr) < np.inf
        P = {"mtt_rothermel_SB": arrival(os.path.join(ps.SM, "baselines_le", f"event_{eid}_forecast_mtt_rothermel_SB_arrival_h.tif")) <= ev.t_end,
             "mtt_rothermel_pinn_pooled_LOO": arrival(os.path.join(GEN, f"event_{eid}_forecast_pooledLOFO_arrival_h.tif")) <= ev.t_end}
        sl = crop_box(ev, [obs] + list(P.values())); ext = extent(ev, sl); axE = axs[r, 2]
        for c, (mdl, pred) in enumerate(P.items()):
            ax = axs[r, c]; k = classes(pred, obs)
            ax.imshow(k[sl], extent=ext, cmap=CM, vmin=-0.5, vmax=3.5, interpolation="nearest")
            ax.contour(*cgrid(ext, seed[sl].shape), seed[sl].astype(float), levels=[0.5], colors=[ps.INK], linewidths=0.6, linestyles="dashed")
            ps.clean_map(ax); ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            h, mi, fa = (k == 1).sum() * 0.09, (k == 2).sum() * 0.09, (k == 3).sum() * 0.09; sor = 2 * h / max(2 * h + mi + fa, 1e-9)
            d = displacement(pred, obs)
            ax.set_title(f"Sørensen {sor:.2f} · hit {h:,.0f} ha · miss {mi:,.0f} ha · false alarm {fa:,.0f} ha", fontsize=5.3, color=ps.INK2, pad=2)
            axE.plot(np.sort(d), np.linspace(0, 1, len(d)), color=ps.MODEL[mdl][1], lw=1.2, label=f"{ps.MODEL[mdl][0]}: median {np.median(d):+,.0f} m".replace("-", "−"))
            rows.append({"event_id": eid, "model": mdl, "hit_ha": h, "miss_ha": mi, "false_alarm_ha": fa, "sorensen_end": sor,
                         "disp_median_m": float(np.median(d)), "disp_p10_m": float(np.percentile(d, 10)), "disp_p90_m": float(np.percentile(d, 90)),
                         "reference": "perimeter" if ev.perimeter is not None else "VIIRS footprints"})
            letter(ax, f"{'AB'[c]}{r + 1}")
        small_scale(axs[r, 0], ext)
        axE.axvline(0, color=ps.INK3, lw=0.6); axE.set_ylabel("Cumulative share of\nobserved boundary"); axE.set_ylim(0, 1.02)
        if r == len(ids) - 1: axE.set_xlabel("Signed boundary displacement (m)\n+ = predicted boundary beyond observed")
        md_ = {x["model"]: x["disp_median_m"] for x in rows if x["event_id"] == eid}; fm_ = lambda v: f"{v:+,.0f}".replace("-", "−")
        axE.axhline(0.5, color=ps.GRID, lw=0.5, ls=":", zorder=0)
        axE.set_title(f"median {fm_(md_['mtt_rothermel_SB'])} m (standard), {fm_(md_['mtt_rothermel_pinn_pooled_LOO'])} m (calibrated)", fontsize=5.0, loc="right", color=ps.INK2, pad=2); ps.panel(axE, f"C{r + 1}", x=-0.30, y=1.04)
        e = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv")).set_index("event_id").loc[eid]
        axs[r, 0].text(-0.06, 0.5, f"Fire {eid}\n{e.zone}, {pd.Timestamp(e.start):%b %Y}", transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=6)
    axs[0, 0].set_title("Standard Rothermel (Scott & Burgan)\n" + axs[0, 0].get_title(), fontsize=5.6, pad=2)
    axs[0, 1].set_title("PINN-calibrated Rothermel (leave-one-fire-out)\n" + axs[0, 1].get_title(), fontsize=5.6, pad=2)
    f.legend(handles=[Patch(color=c, label=n) for n, c in ps.ERRCLS.items()] + [Line2D([], [], color=ps.INK, lw=0.7, ls="--", label="Forecast seed (detections ≤ 24 h)")]
             + [Line2D([], [], color=ps.MODEL[k][1], lw=1.2, label=f"(C) {ps.MODEL[k][0]}") for k in ["mtt_rothermel_SB", "mtt_rothermel_pinn_pooled_LOO"]],
             loc="lower center", ncol=3, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, -0.004))
    return f, pd.DataFrame(rows)


if __name__ == "__main__":
    ids = reps(); which = sys.argv[1:] or ["8", "9"]
    if "8" in which:
        f, I = fig08(ids); ps.export(f, "08_Fire_Spread_Progression", "Fig08_spread_progression"); ps.save_data(I, "fig08_fires")
        ps.log("Fig08_spread_progression", {"fires": ids})
    if "9" in which:
        f, E = fig09(ids); ps.export(f, "09_Residual_Analysis", "Fig09_forecast_error_maps"); ps.save_data(E, "fig09_error_classes")
        ps.log("Fig09_forecast_error_maps", {"fires": ids}); print(E.round(2).to_string())
