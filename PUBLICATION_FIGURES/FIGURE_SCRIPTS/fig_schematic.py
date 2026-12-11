"""Method schematic (main figure): data -> per-fire Rothermel-PINN reconstruction -> leave-one-fire-out pooling ->
minimum-travel-time forecast of an unseen fire -> evaluation. Every statement is taken from the pipeline code:
m3_pinn.py (form 'rothermel'), m5_pooled_forecast.py, m4_mtt_baseline.py, p5_cfd_wind.py, spread_common.evaluate/split,
a4_generalisation.py. Drawn in millimetres on a 183 mm canvas.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pubstyle as ps

W, H = 183.0, 86.0
C_IN, C_PINN, C_POOL, C_FC, C_EV = "#6b6b6b", ps.MODEL["pinn_rothermel"][1], ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1], ps.MODEL["mtt_rothermel_SB"][1], ps.INK


def box(ax, x, y, w, h, title, lines, col, fs=5.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec=col, lw=0.8))
    ax.add_patch(FancyBboxPatch((x, y + h - 5.2), w, 5.2, boxstyle="round,pad=0,rounding_size=1.6", fc=col, ec=col, lw=0.8))
    ax.add_patch(plt.Rectangle((x, y + h - 5.2), w, 2.0, fc=col, ec="none"))
    ax.text(x + 2, y + h - 2.6, title, color="white", fontsize=6.2, fontweight="bold", va="center")
    yy = y + h - 7.6
    for ln in lines:
        if ln == "": yy -= 1.6; continue
        ax.text(x + 2, yy, ln, fontsize=fs, va="top", color=ps.INK, linespacing=1.25); yy -= 3.2 * (ln.count("\n") + 1)


def arrow(ax, a, b, col=ps.INK2, rad=0.0, label=None, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=col, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if label: ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=5.2, color=col, ha="center", va="bottom")


def main():
    f = plt.figure(figsize=(W / 25.4, H / 25.4)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    # inputs
    box(ax, 1, 21, 40, 64, "Inputs (per fire, 30 m grid)", [
        "VIIRS 375 m active fire:", "  scan × track footprints,", "  overpass times", "",
        "Perimeters: EFFIS / Copernicus EMS", "  (29 of 66 fires)", "",
        "Living England → 11 fuel classes", "  → Scott & Burgan models", "",
        "Copernicus DEM GLO-30 → slope", "",
        "ERA5-Land hourly: u10, v10,", "  T, RH → fine-fuel moisture", "  (Simard EMC)", "",
        "Terrain wind: mass-consistent", "  solver, 90 m, two unit solves"], C_IN)
    # stage A
    box(ax, 46, 44, 64, 41, "A  Rothermel-PINN reconstruction (each fire)", [
        "Arrival time T(x, y): MLP with Fourier features", "",
        "Physics: anisotropic eikonal  |∇T| · R = 1", "R = adj$_{fuel}$ · R$_{0,\\mathrm{SB}}$(fuel, m)",
        "      · (1 + c$_w$ φ$_w$(U·n) + c$_s$ φ$_s$(tan β·n))", "",
        "Observations as constraints: detected cells burned", "by each overpass; new cells not yet burned at the", "previous one; perimeter inside / outside at the end", "",
        "Learned: ln adj (per fuel), ln c$_w$, ln c$_s$", "Priors: ln adj ~ N(0, 1); ln c ~ N(0, 0.5)"], C_PINN)
    # stage B
    box(ax, 46, 1, 64, 37, "B  Pooling across fires", [
        "Leave one fire out: parameters of all OTHER", "training fires", "",
        "ln adj$_{fuel}$: mean weighted by the area of that", "fuel burned in each reconstruction",
        "c$_w$, c$_s$: weighted medians", "",
        "All 43 fires + event bootstrap → fuel", "parameter table for England (RQ3)"], C_POOL)
    # stage C
    box(ax, 115, 44, 67, 41, "C  Forecast of an unseen fire", [
        "Seed: detections in the first 24 h", "Minimum-travel-time spread to 96 h with the", "pooled parameters", "",
        "Compared with:", "  • standard Rothermel (Scott & Burgan, adj = 1,", "    c$_w$ = c$_s$ = 1)",
        "  • data-only network (same constraints, no physics)", "",
        "Wind ablation (RQ2): terrain wind vs uniform", "ERA5-Land wind"], C_FC)
    # evaluation
    box(ax, 115, 1, 67, 37, "D  Evaluation (unit = fire)", [
        "Scored on detections 24–72 h: burned-area", "Sørensen, hit rate, false-alarm area", "",
        "Spatial CV: leave-one-fire-out, 25/50/100 km", "buffers, k-means blocks, upland ↔ lowland", "",
        "Frozen 2025–26 hold-out: run once", "Event bootstrap CIs, paired Wilcoxon + BH"], C_EV)
    box(ax, 1, 1, 40, 16, "Fires (tier A/A+)", ["43 training fires, 2012–2024", "23 hold-out fires, 2025–2026"], C_IN)
    arrow(ax, (41, 64), (46, 64))
    arrow(ax, (78, 44), (78, 38), label="parameters per fire", lx=13, ly=-1.6)
    arrow(ax, (110, 30), (115, 50), col=C_POOL)
    arrow(ax, (148.5, 44), (148.5, 38))
    return f


if __name__ == "__main__":
    ps.export(main(), "04_Model_Performance", "Fig18_method_schematic")
    ps.log("Fig18_method_schematic", {"source": "m3_pinn.py (rothermel form), m5_pooled_forecast.py, m4_mtt_baseline.py, p5_cfd_wind.py, a4_generalisation.py"})
