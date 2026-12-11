"""Master plotting configuration for the spread-paper figure package.

One place for: typography (Cambria, checked at import), journal sizes, colour palettes by scientific role, map
furniture (scale bar, north arrow), panel labels, four-format export and a palette accessibility check.
Every figure script imports this module; nothing here reads or writes project data.
"""
import os, sys, json, datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PF = os.path.join(ROOT, "PUBLICATION_FIGURES")
SM = os.path.join(ROOT, "08_spread_model")

# ---------------------------------------------------------------- typography (Cambria, verified, never substituted)
_cam = [f for f in fm.fontManager.ttflist if f.name == "Cambria"]
if not any(f.weight in (400, "normal") and f.style == "normal" for f in _cam) or not any(f.weight in (700, "bold") for f in _cam):
    raise RuntimeError("Cambria (regular + bold) is not available to Matplotlib; refusing to substitute another font.")
MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 89 * MM, 120 * MM, 183 * MM          # journal column widths (inches)
INK, INK2, INK3 = "#1a1a1a", "#5c5c5c", "#9a9a9a"
GRID, AXIS, PAPER = "#e9e9e9", "#bdbdbd", "#ffffff"
plt.rcParams.update({
    "font.family": "Cambria", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3, "legend.fontsize": 6.3, "legend.title_fontsize": 6.5, "figure.titlesize": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic", "mathtext.bf": "Cambria:bold",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.titleweight": "normal",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "figure.facecolor": PAPER,
    "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "lines.linewidth": 1.0, "patch.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",            # embedded TrueType in PDF; editable text in SVG
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# ---------------------------------------------------------------- colour: OKLab + colour-vision-deficiency check
def _lin(c):
    c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(hexcol):
    l = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                          [0.0883024619, 0.2817188376, 0.6299787005]]) @ _lin(to_rgb(hexcol)))
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ l


_CVD = {"deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
        "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
        "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}   # Machado 2009, severity 1


def _sim(hexcol, kind):
    lin = np.clip(np.array(_CVD[kind]) @ _lin(to_rgb(hexcol)), 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in np.clip(srgb, 0, 1))


def delta_e(a, b): return float(np.linalg.norm(oklab(a) - oklab(b)) * 100)


def check_palette(name, colours, pairs="all", surface="#ffffff"):
    """Normal-vision and CVD separation (OKLab dE x100) for every pair (or adjacent pairs) + grey-scale lightness spread."""
    idx = [(i, j) for i in range(len(colours)) for j in range(i + 1, len(colours))] if pairs == "all" else [(i, i + 1) for i in range(len(colours) - 1)]
    nv = min(delta_e(colours[i], colours[j]) for i, j in idx)
    cvd = min(delta_e(_sim(colours[i], k), _sim(colours[j], k)) for i, j in idx for k in _CVD)
    L = sorted(oklab(c)[0] for c in colours)
    rep = {"palette": name, "n": len(colours), "pairs": pairs, "min_dE_normal": round(nv, 1), "min_dE_cvd": round(cvd, 1),
           "min_lightness_step": round(float(np.min(np.diff(L))) * 100, 1) if len(L) > 1 else None,
           "verdict": "PASS" if nv >= 15 and cvd >= 8 else ("PASS with secondary encoding" if nv >= 15 and cvd >= 6 else "NEEDS secondary encoding")}
    return rep


# ---------------------------------------------------------------- palettes by scientific role
# Fuel classes (Living England -> fuel). Ecological hues; lightness also varies so classes survive grey-scale.
FUEL = {0: ("Non-burnable", "#d9d9d9"), 1: ("Semi-natural grassland", "#c9c27a"), 2: ("Improved grassland", "#8fc46a"),
        3: ("Heather", "#8a4f8f"), 4: ("Bog", "#6b5a2e"), 5: ("Bracken", "#c2662d"), 6: ("Fen / marsh / swamp", "#4f9c9a"),
        7: ("Scrub", "#7f8c3a"), 8: ("Broadleaf woodland", "#3c7d3a"), 9: ("Conifer woodland", "#1f4d32"), 10: ("Arable", "#e8d6a0")}
FUEL_CMAP = ListedColormap([FUEL[k][1] for k in range(11)])
# Arrival time / burn progression: perceptually uniform warm sequential (early = dark, late = pale)
ARRIVAL = plt.get_cmap("inferno_r").copy() if False else LinearSegmentedColormap.from_list(
    "arrival", ["#3b0f4f", "#7a1d58", "#b8324e", "#e2603a", "#f59b3a", "#f9d27a", "#fcf4c8"])
# Terrain: natural, lightness-monotonic (low green -> upland ochre -> high grey-white); used under a hillshade
TERRAIN = LinearSegmentedColormap.from_list("terrain_nat", ["#2f5d3a", "#56804a", "#8ea36a", "#c2b98a", "#dccfb4", "#f2ede6"])
# Wind magnitude (speed-up ratio): diverging about 1 (sheltered teal <- 1 -> exposed copper)
WINDDIV = LinearSegmentedColormap.from_list("speedup", ["#1d6a72", "#7fb2b4", "#f0efea", "#d9a26d", "#8f4a1c"])
# Correlation: balanced diverging, purple (negative) / orange-brown (positive); grey midpoint; arms matched in OKLab L
CORR = LinearSegmentedColormap.from_list("corr", ["#55408f", "#b1a2d6", "#f2f2f2", "#d99f70", "#7f3a0e"])
# Performance: neutral-to-positive sequential (grey -> teal-green)
PERF = LinearSegmentedColormap.from_list("perf", ["#f2f2f2", "#b9d8cf", "#6aa99a", "#2f7466", "#123f36"])
# Uncertainty: restrained single-hue sequential (pale -> slate)
UNC = LinearSegmentedColormap.from_list("unc", ["#f7f7f5", "#c9ced6", "#8e99aa", "#55627a", "#26314a"])
# Model identity (fixed order, never cycled). Data-only network = neutral reference grey.
MODEL = {"mtt_rothermel_pinn_pooled_LOO": ("PINN-calibrated Rothermel", "#e07b2a"),
         "mtt_rothermel_SB": ("Standard Rothermel", "#1f5fa8"),
         "pinn_rothermel": ("Rothermel-PINN (fitted)", "#3fb59a"),
         "dataonly": ("Data-only network", "#7a7a7a")}
# Variable groups (correlation suite); always shown with group position + labels as secondary encoding
GROUP = {"Weather": "#2a6fb0", "Fuel": "#5d8f3a", "Fire": "#c4581c", "Timing": "#8a8a8a", "Terrain-wind": "#7a4f9a"}
# Error classes for burned-area maps (hit / miss / false alarm), CVD-safe trio + neutral
ERRCLS = {"Correctly predicted burned": "#2f7466", "Missed (observed only)": "#c4581c", "False alarm (predicted only)": "#7a4f9a"}


# ---------------------------------------------------------------- helpers
def fig(width=DOUBLE, height=None, **kw):
    return plt.figure(figsize=(width, height or width * 0.6), **kw)


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", color=INK)


def clean_map(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); ax.set_xlabel(""); ax.set_ylabel("")
    for s in ax.spines.values(): s.set_visible(False)


def scale_bar(ax, length_m, label=None, loc=(0.06, 0.06), height_frac=0.012, gap=1.8, halo=False):
    """Alternating two-segment bar in map units (metres, projected CRS)."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    X = x0 + loc[0] * (x1 - x0); Y = y0 + loc[1] * (y1 - y0); h = height_frac * (y1 - y0)
    for k, fc in enumerate([INK, PAPER]):
        ax.add_patch(plt.Rectangle((X + k * length_m / 2, Y), length_m / 2, h, fc=fc, ec=INK, lw=0.5, zorder=20))
    t = ax.text(X + length_m / 2, Y + gap * h, label or f"{length_m / 1000:g} km", ha="center", va="bottom", fontsize=6, color=INK, zorder=20)
    if halo:
        import matplotlib.patheffects as pe
        t.set_path_effects([pe.withStroke(linewidth=1.6, foreground=PAPER)])


def north_arrow(ax, loc=(0.94, 0.90), size=0.05):
    x, y = loc
    ax.annotate("", xy=(x, y + size), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=7), zorder=20)
    ax.text(x, y + size + 0.01, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, fontweight="bold", zorder=20)


def hillshade(dem, dx=30.0, az=315, alt=45):
    gy, gx = np.gradient(np.nan_to_num(dem, nan=np.nanmean(dem)), dx)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    a, z = np.radians(360 - az + 90), np.radians(90 - alt)
    return np.clip(np.cos(z) * np.cos(slope) + np.sin(z) * np.sin(slope) * np.cos(a - aspect), 0, 1)


def export(f, folder, stem, tiff=True):
    """PDF (vector, embedded fonts) + SVG (editable) + PNG 600 dpi + TIFF 600 dpi (LZW)."""
    out = os.path.join(PF, folder); os.makedirs(out, exist_ok=True); paths = []
    for ext in ("pdf", "svg", "png") + (("tiff",) if tiff else ()):
        p = os.path.join(out, f"{stem}.{ext}")
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        f.savefig(p, **kw); paths.append(p)
    plt.close(f)
    log(stem, {"files": [os.path.relpath(p, PF) for p in paths]})
    return paths


def log(stem, info):
    """Append to FIGURE_MANIFEST/manifest.jsonl (figure, files, script, data sources, n, notes)."""
    os.makedirs(os.path.join(PF, "FIGURE_MANIFEST"), exist_ok=True)
    rec = {"figure": stem, "time_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
           "script": os.path.basename(sys.argv[0]), **info}
    with open(os.path.join(PF, "FIGURE_MANIFEST", "manifest.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def save_data(df, stem):
    """Every plotted number is written next to the figure (FIGURE_DATA/<stem>.csv)."""
    p = os.path.join(PF, "FIGURE_DATA", f"{stem}.csv"); os.makedirs(os.path.dirname(p), exist_ok=True)
    df.to_csv(p, index=False); return p


if __name__ == "__main__":                     # palette accessibility report -> FIGURE_MANIFEST/validation_log.md
    rows = [check_palette("Fuel classes (11, adjacent in legend)", [v[1] for v in FUEL.values()], pairs="adjacent"),
            check_palette("Fuel classes (11, all pairs)", [v[1] for v in FUEL.values()], pairs="all"),
            check_palette("Model identity (4)", [v[1] for v in MODEL.values()]),
            check_palette("Variable groups (5)", list(GROUP.values())),
            check_palette("Error classes (3)", list(ERRCLS.values()))]
    for nm, cm in [("Correlation diverging arms", CORR), ("Speed-up diverging arms", WINDDIV)]:
        lo, hi = [matplotlib.colors.to_hex(cm(v)) for v in (0.0, 1.0)]; mlo, mhi = [matplotlib.colors.to_hex(cm(v)) for v in (0.25, 0.75)]
        rows.append({"palette": nm, "arm_L_dark": [round(oklab(lo)[0], 3), round(oklab(hi)[0], 3)],
                     "arm_L_mid": [round(oklab(mlo)[0], 3), round(oklab(mhi)[0], 3)], "min_dE_cvd_poles": round(min(delta_e(_sim(lo, k), _sim(hi, k)) for k in _CVD), 1)})
    for nm, cm in [("Arrival time", ARRIVAL), ("Terrain", TERRAIN), ("Performance", PERF), ("Uncertainty", UNC)]:
        L = [oklab(matplotlib.colors.to_hex(cm(v)))[0] for v in np.linspace(0, 1, 11)]
        rows.append({"palette": nm, "lightness_monotonic": bool(np.all(np.diff(L) > 0) or np.all(np.diff(L) < 0)), "L_range": [round(min(L), 2), round(max(L), 2)]})
    lines = ["# Palette accessibility log", "", "OKLab ΔE×100; CVD simulated with Machado et al. (2009), severity 1 (deutan, protan, tritan).",
             "Targets: normal-vision ΔE ≥ 15; CVD ΔE ≥ 8 (6–8 only with secondary encoding).", ""]
    lines += ["- " + json.dumps(r, ensure_ascii=False) for r in rows]
    p = os.path.join(PF, "FIGURE_MANIFEST", "validation_log.md"); open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
