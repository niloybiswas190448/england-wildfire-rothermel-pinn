"""Maps: Fig 5 study area (Europe / UK / England), Fig 6 environmental and fuel layers, Fig 7 event distribution.
CRS: British National Grid (EPSG:27700) for UK/England; ETRS89-LAEA (EPSG:3035) for the European locator.
Inputs (read-only): 00_boundaries/*, FIGURE_DATA/national/* (prep_national_layers.py), FirEUrisk Europe fuel map (land mask:
code 7 = water), HadUK-Grid v1.3.2.0 1 km monthly (2001-2025), 08_spread_model/events/events_spread.csv.
"""
import os, glob
import numpy as np, pandas as pd, geopandas as gpd, rasterio, xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, Normalize, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import rasterize
import pubstyle as ps

B = os.path.join(ps.ROOT, "00_boundaries"); NAT = os.path.join(ps.ROOT, r"PUBLICATION_FIGURES\FIGURE_DATA\national")
SA = gpd.read_file(os.path.join(B, "england_study_area_5km_buffer_EPSG27700.gpkg")).to_crs(27700)
ENG = gpd.read_file(os.path.join(B, "england_2024_BFC_EPSG27700.gpkg")).to_crs(27700)
UK = gpd.read_file(os.path.join(B, "Countries_December_2024_Boundaries_UK_BGC.gpkg")).to_crs(27700)
NAMECOL = [c for c in UK.columns if c.upper().startswith("CTRY") and c.upper().endswith("NM")][0]
LAND, SEA_TXT = "#ececea", "#8aa1b4"
UPLANDS = {"Dartmoor": (262e3, 78e3), "Exmoor": (282e3, 138e3), "Peak District": (410e3, 385e3), "N. York Moors": (472e3, 497e3),
           "Lake District": (330e3, 512e3), "N. Pennines": (378e3, 545e3), "Cheviots": (392e3, 618e3), "S. Pennines": (398e3, 430e3)}  # label anchors (approx.)
SEQ = {"slope": LinearSegmentedColormap.from_list("slope", ["#f6f2ea", "#d3bf9c", "#9a7a4b", "#5a3e1e"]),
       "peat": LinearSegmentedColormap.from_list("peat", ["#f4f1e6", "#c6b98f", "#8a7748", "#3f3420"]),
       "rain": LinearSegmentedColormap.from_list("rain", ["#f3f6f9", "#a9c4dc", "#4f86b4", "#173f66"]),
       "tmax": LinearSegmentedColormap.from_list("tmax", ["#fbf2e8", "#f0b98d", "#cf6a3a", "#7f2410"]),
       "wind": LinearSegmentedColormap.from_list("wind", ["#f1f6f5", "#a7cfc9", "#4c9a93", "#1b524f"])}


def outline(ax, gdf, **kw):
    """Draw polygon boundaries with ax.plot (geopandas treats a tuple linestyle as one style per geometry)."""
    from shapely.geometry import LineString, MultiLineString
    for g in gdf.boundary:
        for part in (g.geoms if isinstance(g, MultiLineString) else [g]):
            x, y = part.xy; ax.plot(x, y, **kw)


_LAND = {}


def land_mask(shape, ext):
    if shape not in _LAND:
        from rasterio.transform import from_bounds
        T = from_bounds(ext[0], ext[2], ext[1], ext[3], shape[1], shape[0])
        _LAND[shape] = rasterize(((g, 1) for g in UK.geometry), out_shape=shape, transform=T, fill=0, dtype='uint8').astype(bool)
    return _LAND[shape]


def raster(name, land=True):
    with rasterio.open(os.path.join(NAT, f"national_{name}_250m.tif")) as s:
        a = s.read(1).astype(float); b = s.bounds
        if s.nodata is not None and np.isfinite(s.nodata): a[a == s.nodata] = np.nan
    ext = (b.left, b.right, b.bottom, b.top)
    if land: a[~land_mask(a.shape, ext)] = np.nan
    return a, ext


def eng_frame(ax, pad=8e3):
    x0, y0, x1, y1 = SA.total_bounds; ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad); ps.clean_map(ax)


def context(ax):
    UK[UK[NAMECOL] != "England"].plot(ax=ax, color=LAND, lw=0, zorder=0)
    UK[UK[NAMECOL] == "England"].boundary.plot(ax=ax, color="#8c8c8c", lw=0.25, zorder=6)


def cbar(f, ax, mappable, label, ticks=None, fmt=None):
    cax = ax.inset_axes([0.05, 0.94, 0.38, 0.025])
    cb = f.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks, format=fmt)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
    cb.set_label(label, fontsize=5.8, labelpad=1.5); cb.ax.xaxis.set_label_position("top")
    return cb


def events():
    e = pd.read_csv(os.path.join(ps.SM, "events", "events_spread.csv"))
    e = e[e.tier.isin(["A", "A+"])].copy()
    e["x"] = (e.dom_x0 + e.dom_x1) / 2; e["y"] = (e.dom_y0 + e.dom_y1) / 2
    e["split"] = np.where(e.holdout, "Temporal hold-out (2025-26)", "Training (2012-24)")
    e["perimeter"] = e.perimeter_source.fillna("none").ne("none")
    return e


# --------------------------------------------------------------------------------------------------------- Fig 5
def fig05():
    f = plt.figure(figsize=(ps.DOUBLE, ps.DOUBLE * 0.80))
    gs = f.add_gridspec(2, 2, width_ratios=[1, 2.05], height_ratios=[1, 1.35], wspace=0.04, hspace=0.08, left=0.01, right=0.99, top=0.97, bottom=0.02)
    axA, axB, axC = f.add_subplot(gs[0, 0]), f.add_subplot(gs[1, 0]), f.add_subplot(gs[:, 1])
    # A: Europe (LAEA)
    with rasterio.open(os.path.join(ps.ROOT, r"03_fuel_vegetation_soil\F10_European_fuel_map\FirEUrisk_Europe_fuel_map.tif")) as s:
        a = s.read(1, out_shape=(s.height // 5, s.width // 5)); bb = s.bounds
    axA.imshow(np.where(a != 7, 1.0, np.nan), extent=(bb.left, bb.right, bb.bottom, bb.top), cmap=ListedColormap([LAND]), interpolation="nearest")
    uk3035 = UK.to_crs(3035)
    uk3035[uk3035[NAMECOL] != "England"].plot(ax=axA, color="#b9b9b6", lw=0)
    uk3035[uk3035[NAMECOL] == "England"].plot(ax=axA, color=ps.INK, lw=0)
    x0, y0, x1, y1 = uk3035.total_bounds
    axA.add_patch(plt.Rectangle((x0 - 3e4, y0 - 3e4), x1 - x0 + 6e4, y1 - y0 + 6e4, fill=False, ec=ps.INK, lw=0.6))
    axA.set_xlim(2.55e6, 5.95e6); axA.set_ylim(1.40e6, 4.85e6); ps.clean_map(axA)
    axA.add_patch(plt.Rectangle((0, 0), 1, 1, transform=axA.transAxes, fill=False, ec=ps.AXIS, lw=0.5))
    axA.text(0.04, 0.05, "ETRS89-LAEA", transform=axA.transAxes, fontsize=5.4, color=ps.INK3)
    ps.scale_bar(axA, 500e3, loc=(0.60, 0.06)); ps.panel(axA, "A", x=0.02, y=0.90)
    # B: UK (BNG)
    UK[UK[NAMECOL] != "England"].plot(ax=axB, color="#cfcfcc", ec="white", lw=0.3)
    ENG.plot(ax=axB, color=ps.INK, lw=0)
    outline(axB, SA, color="#c4581c", lw=0.5, ls=(0, (2, 1)))
    for nm, g in UK.groupby(NAMECOL):
        if nm == "England": continue
        p = max(g.geometry.iloc[0].geoms, key=lambda q: q.area).centroid if g.geometry.iloc[0].geom_type == "MultiPolygon" else g.geometry.iloc[0].centroid
        axB.text(p.x, p.y, nm.replace("Northern Ireland", "N. Ireland"), fontsize=5.6, color=ps.INK2, ha="center", va="center")
    xb0, yb0, xb1, yb1 = UK.total_bounds
    axB.set_xlim(xb0 - 1e4, xb1 + 1e4); axB.set_ylim(yb0 - 1e4, 1.0e6); ps.clean_map(axB)
    axB.add_patch(plt.Rectangle((0, 0), 1, 1, transform=axB.transAxes, fill=False, ec=ps.AXIS, lw=0.5))
    ps.scale_bar(axB, 200e3, loc=(0.05, 0.30)); ps.panel(axB, "B", x=0.02, y=0.94)
    axB.legend(handles=[Patch(color=ps.INK, label="England"), Line2D([], [], color="#c4581c", lw=0.8, ls=(0, (2, 1)), label="Study area (England + 5 km)")],
               loc="upper right", fontsize=5.4, frameon=False, handlelength=1.4, bbox_to_anchor=(1.0, 0.99))
    # C: England relief
    dem, ext = raster("dem"); dem = np.clip(dem, 0, None)
    hs = ps.hillshade(dem * 4, dx=250.0)
    norm = PowerNorm(0.55, 0, 800); rgb = ps.TERRAIN(norm(np.nan_to_num(dem)))[..., :3] * (0.62 + 0.38 * hs)[..., None]
    rgba = np.dstack([rgb, np.isfinite(dem).astype(float)])
    context(axC)
    axC.imshow(rgba, extent=ext, interpolation="bilinear", zorder=2)
    outline(axC, SA, color="#c4581c", lw=0.5, ls=(0, (2, 1)), zorder=7)
    for nm, (x, y) in UPLANDS.items():
        axC.text(x, y, nm, fontsize=5.6, ha="center", va="center", color=ps.INK, zorder=9,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.65))
    eng_frame(axC); ps.scale_bar(axC, 100e3, loc=(0.68, 0.05)); ps.north_arrow(axC, loc=(0.93, 0.86))
    cbar(f, axC, plt.cm.ScalarMappable(norm=norm, cmap=ps.TERRAIN), "Elevation (m a.s.l.)", ticks=[0, 50, 100, 200, 400, 600, 800])
    axC.text(0.99, 0.005, "Copernicus GLO-30 DEM, 250 m mean; hillshade ×4 vertical exaggeration", transform=axC.transAxes,
             ha="right", fontsize=5.2, color=ps.INK3)
    ps.panel(axC, "C", x=0.0, y=0.985)
    return f


# --------------------------------------------------------------------------------------------------------- Fig 6
def haduk_clim(var, months, how="sum"):
    fs = sorted(glob.glob(os.path.join(ps.ROOT, rf"02_weather_climate\W3_HadUK_Grid\1km\mon\{var}\*.nc")))
    vals = []
    for fn in fs:
        with xr.open_dataset(fn) as d:
            v = d[var].where(d.month_number.isin(months), drop=True)
            vals.append((v.sum("time", min_count=len(months)) if how == "sum" else v.mean("time")).values)
            x, y = d.projection_x_coordinate.values, d.projection_y_coordinate.values
    m = np.nanmean(np.stack(vals), 0)
    dx = x[1] - x[0]; ext = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dx / 2, y[-1] + dx / 2)
    if y[0] < y[-1]: m = m[::-1]; ext = (ext[0], ext[1], ext[2], ext[3])
    from rasterio.transform import from_origin
    T = from_origin(ext[0], ext[3], dx, dx)
    mask = rasterize(((g, 1) for g in SA.geometry), out_shape=m.shape, transform=T, fill=0, dtype="uint8").astype(bool)
    m[~mask] = np.nan
    return m, ext, len(fs)


def fig06():
    f, axs = plt.subplots(2, 3, figsize=(ps.DOUBLE, ps.DOUBLE * 0.86), gridspec_kw=dict(wspace=0.02, hspace=0.03, left=0.005, right=0.995, top=0.985, bottom=0.075))
    info = {}
    # A fuel classes
    fu, ext = raster("fuel"); ax = axs[0, 0]; context(ax)
    ax.imshow(np.ma.masked_invalid(fu), extent=ext, cmap=ps.FUEL_CMAP, vmin=-0.5, vmax=10.5, interpolation="nearest", zorder=2)
    out = np.isnan(fu) & np.isfinite(raster("dem")[0])
    ax.imshow(np.where(out, 1.0, np.nan), extent=ext, cmap=ListedColormap(["#f7f7f7"]), interpolation="nearest", zorder=1)
    tot = np.isfinite(fu).sum(); share = {k: (fu == k).sum() / tot for k in range(11)}
    hand = [Patch(color=ps.FUEL[k][1], label=f"{ps.FUEL[k][0]} ({100 * share[k]:.0f} %)") for k in [3, 4, 5, 1, 2, 6, 7, 8, 9, 10, 0]]
    f.legend(handles=hand, loc="lower center", ncol=6, fontsize=5.6, frameon=False, handlelength=1.1, handleheight=0.9, columnspacing=1.2,
             bbox_to_anchor=(0.5, 0.0), title="A: model fuel class from Living England (share of England's mapped area)", title_fontsize=5.8)
    info["fuel_share"] = {ps.FUEL[k][0]: round(float(v), 4) for k, v in share.items()}
    # B slope
    sl, ext = raster("slope"); ax = axs[0, 1]; context(ax)
    n = PowerNorm(0.6, 0, 20); im = ax.imshow(sl, extent=ext, cmap=SEQ["slope"], norm=n, interpolation="bilinear", zorder=2)
    cbar(f, ax, im, "Slope (°)", ticks=[0, 2, 5, 10, 15, 20])
    # C peat depth
    pe, ext = raster("peat"); ax = axs[0, 2]; context(ax)
    dem, _ = raster("dem"); ax.imshow(np.where(np.isfinite(dem), 1.0, np.nan), extent=ext, cmap=ListedColormap(["#f3f3f1"]), interpolation="nearest", zorder=1)
    n = PowerNorm(0.6, 0, 300); im = ax.imshow(pe, extent=ext, cmap=SEQ["peat"], norm=n, interpolation="nearest", zorder=2)
    cbar(f, ax, im, "Peat depth (cm)", ticks=[10, 50, 100, 200, 300])
    # D-F climate (HadUK-Grid 2001-2025)
    for ax, (var, mon, how, cm, lab, nrm) in zip(axs[1], [
            ("rainfall", [3, 4, 5], "sum", "rain", "Spring rainfall (mm)", None),
            ("tasmax", [6, 7, 8], "mean", "tmax", "Summer max. temperature (°C)", None),
            ("sfcWind", [3, 4, 5], "mean", "wind", "Spring wind speed (m s$^{-1}$)", None)]):
        m, ext, ny = haduk_clim(var, mon, how); context(ax)
        lo, hi = np.nanpercentile(m, [2, 98]); nrm = Normalize(lo, hi)            # 2-98th percentile stretch, stated in caption
        im = ax.imshow(m, extent=ext, cmap=SEQ[cm], norm=nrm, interpolation="bilinear", zorder=2)
        cbar(f, ax, im, lab); info[var] = {"years": ny, "p5": round(float(np.nanpercentile(m, 5)), 2), "p95": round(float(np.nanpercentile(m, 95)), 2)}
    for k, ax in enumerate(axs.ravel()):
        SA.boundary.plot(ax=ax, color=ps.INK3, lw=0.3, zorder=7); eng_frame(ax)
        ps.panel(ax, "ABCDEF"[k], x=0.86, y=0.90)
    ps.scale_bar(axs[0, 0], 100e3, loc=(0.62, 0.05)); ps.north_arrow(axs[0, 0], loc=(0.92, 0.62))
    return f, info


# --------------------------------------------------------------------------------------------------------- Fig 7
def fig07():
    e = events(); f = plt.figure(figsize=(ps.DOUBLE, ps.DOUBLE * 0.66))
    axA = f.add_axes([0.0, 0.0, 0.50, 1.0]); axB = f.add_axes([0.58, 0.70, 0.40, 0.26]); axC = f.add_axes([0.58, 0.38, 0.40, 0.22]); axD = f.add_axes([0.58, 0.08, 0.40, 0.21])
    dem, ext = raster("dem"); hs = ps.hillshade(np.clip(dem, 0, None) * 4, dx=250.0)
    context(axA); axA.imshow(np.where(np.isfinite(dem), 0.80 + 0.20 * hs, np.nan), extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="bilinear", zorder=2)
    SA.boundary.plot(ax=axA, color=ps.INK3, lw=0.3, zorder=7)
    S = lambda ha: 6 + 70 * np.sqrt(np.clip(ha, 1, None) / 1000)
    MK = {"upland": "^", "lowland": "o"}
    for (z, h), g in e.groupby(["zone", "holdout"]):
        axA.scatter(g.x, g.y, s=S(g.hull_area_ha), marker=MK[z], facecolor="white" if h else ps.INK, edgecolor=ps.INK, linewidth=0.7, alpha=0.9, zorder=10)
    pr = e[e.perimeter]
    axA.scatter(pr.x, pr.y, s=7, marker="o", color="#c4581c", zorder=11, lw=0)
    eng_frame(axA); ps.scale_bar(axA, 100e3, loc=(0.66, 0.05)); ps.north_arrow(axA, loc=(0.93, 0.86)); ps.panel(axA, "A", x=0.02, y=0.97)
    hand = [Line2D([], [], marker="o", ls="", mfc=ps.INK, mec=ps.INK, ms=4, label=f"Training, 2012–24 (n = {(~e.holdout).sum()})"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=ps.INK, ms=4, label=f"Temporal hold-out, 2025–26 (n = {e.holdout.sum()})"),
            Line2D([], [], marker="^", ls="", mfc="#9a9a9a", mec="#9a9a9a", ms=4, label=f"Upland (n = {(e.zone == 'upland').sum()})"),
            Line2D([], [], marker="o", ls="", mfc="#9a9a9a", mec="#9a9a9a", ms=4, label=f"Lowland (n = {(e.zone == 'lowland').sum()})"),
            Line2D([], [], marker=".", ls="", color="#c4581c", ms=5, label=f"Independent perimeter (n = {e.perimeter.sum()})")]
    L1 = axA.legend(handles=hand, loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=5.3, frameon=False, labelspacing=0.55, handletextpad=0.4)
    axA.add_artist(L1)
    hs2 = [Line2D([], [], marker="o", ls="", mfc="none", mec=ps.INK2, ms=np.sqrt(S(ha)), label=f"{ha:,} ha") for ha in [10, 100, 1000]]
    axA.legend(handles=hs2, loc="upper left", bbox_to_anchor=(0.0, 0.70), fontsize=5.3, frameon=False, labelspacing=0.9, handletextpad=0.6,
               title="Burned envelope (VIIRS hull)", title_fontsize=5.4, alignment="left")
    # B per year
    yrs = np.arange(e.year.min(), e.year.max() + 1)
    tr = e[~e.holdout].year.value_counts().reindex(yrs, fill_value=0); ho = e[e.holdout].year.value_counts().reindex(yrs, fill_value=0)
    axB.bar(yrs, tr, color=ps.INK, width=0.7); axB.bar(yrs, ho, bottom=tr, color="white", edgecolor=ps.INK, linewidth=0.6, width=0.7)
    axB.axvline(2024.5, color=ps.INK3, lw=0.6, ls=(0, (2, 2))); axB.text(2024.4, axB.get_ylim()[1] * 0.92, "hold-out →", ha="right", fontsize=5.4, color=ps.INK2)
    axB.set_ylabel("Fires"); axB.set_xticks(yrs[::2]); axB.tick_params(axis="x", labelsize=5.6); ps.panel(axB, "B", x=-0.12, y=1.02)
    # C month by zone
    ms = np.arange(1, 13); w = 0.38
    for k, (z, c) in enumerate([("upland", "#56804a"), ("lowland", "#c2b98a")]):
        v = e[e.zone == z].month.value_counts().reindex(ms, fill_value=0)
        axC.bar(ms + (k - 0.5) * w, v, width=w, color=c, label=z.capitalize())
    axC.set_xticks(ms); axC.set_xticklabels(list("JFMAMJJASOND")); axC.set_ylabel("Fires"); axC.legend(fontsize=5.6, frameon=False, loc="upper right")
    ps.panel(axC, "C", x=-0.12, y=1.02)
    # D size by zone (log), perimeter-backed fires outlined
    for k, (z, c) in enumerate([("upland", "#56804a"), ("lowland", "#c2b98a")]):
        g = e[e.zone == z]; yj = k + np.random.default_rng(k).uniform(-0.17, 0.17, len(g))
        axD.scatter(g.hull_area_ha, yj, s=12, color=c, edgecolor=np.where(g.perimeter, "#c4581c", "none"), linewidth=0.8, zorder=3)
        axD.plot([g.hull_area_ha.median()] * 2, [k - 0.3, k + 0.3], color=ps.INK, lw=1.0)
    axD.set_xscale("log"); axD.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}")); axD.set_yticks([0, 1]); axD.set_yticklabels(["Upland", "Lowland"]); axD.set_ylim(-0.6, 1.6)
    axD.set_xlabel("Burned envelope (ha, log scale)")
    axD.text(0.99, 0.99, "bar = median; orange edge = independent perimeter", transform=axD.transAxes, ha="right", va="top", fontsize=5.6, color=ps.INK2)
    ps.panel(axD, "D", x=-0.12, y=1.02)
    return f, e


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["5", "6", "7"]
    if "5" in which:
        ps.export(fig05(), "01_Study_Area", "Fig05_study_area")
        ps.log("Fig05_study_area", {"inputs": ["00_boundaries", "national_dem_250m.tif", "FirEUrisk land mask (code 7 = water)"],
                                    "upland_labels": "approximate label anchors, not boundaries"})
    if "6" in which:
        f, info = fig06(); ps.export(f, "02_Environmental_Maps", "Fig06_environment"); ps.log("Fig06_environment", info)
        ps.save_data(pd.DataFrame([{"layer": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in info.items()]), "fig06_layer_summary")
    if "7" in which:
        f, e = fig07(); ps.export(f, "01_Study_Area", "Fig07_event_distribution")
        ps.save_data(e[["event_id", "x", "y", "year", "month", "zone", "tier", "holdout", "hull_area_ha", "perimeter_source"]], "fig07_events")
        ps.log("Fig07_event_distribution", {"n": len(e), "train": int((~e.holdout).sum()), "holdout": int(e.holdout.sum()), "perimeters": int(e.perimeter.sum())})
    print("maps done", which)
