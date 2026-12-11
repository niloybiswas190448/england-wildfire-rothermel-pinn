"""Graphical abstract for Environmental Modelling & Software (>= 1328 px wide, readable at 13 x 5 cm).
Panels: observed VIIRS progression and PINN reconstruction (crops of Fig. 3, fire 32725), learned fuel multipliers
(Table 3), median growth ratio standard vs calibrated for training and frozen hold-out (endpoints JSON).
Every number is read from result files."""
import os, re, json, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import pubstyle as ps

ROOT = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); PF = os.path.join(ROOT, "PUBLICATION_FIGURES")
F8 = Image.open(os.path.join(PF, "08_Fire_Spread_Progression", "Fig08_spread_progression.png")).convert("RGB")
obs, rec = F8.crop((1560, 250, 2400, 1230)), F8.crop((2800, 250, 3870, 1230))
t3 = pd.read_csv(os.path.join(ROOT, "Q1_MANUSCRIPT", "06_TABLES", "Table3_fuel_factors.csv"), encoding="utf-8-sig")
t3 = t3[t3.iloc[:, 1].astype(str).str.match(r"^[A-Z]{2}\d$")]
val = t3.iloc[:, 3].astype(str).str.extract(r"([\d.]+) \[([\d.]+), ([\d.]+)\]").astype(float)
lab = t3.iloc[:, 0].str.replace("heather (dwarf shrub heath)", "heath", regex=False).str.replace(" and mixed woodland", "", regex=False) \
    .str.replace("semi-natural grassland", "semi-nat. grass", regex=False).str.replace("improved grassland", "improved grass", regex=False) \
    .str.replace("fen / marsh / swamp", "fen", regex=False).str.replace(r" woodland", "", regex=True).str.replace("coniferous", "conifer", regex=False)
order = np.argsort(val[0].values); EP = os.path.join(ROOT, "08_spread_model", "results", "holdout")
e_tr, e_ho = [json.load(open(os.path.join(EP, f"endpoints_{k}.json")))["E1_growth_bias"] for k in ("training", "holdout")]
STD, CAL = ps.MODEL["mtt_rothermel_SB"][1], ps.MODEL["mtt_rothermel_pinn_pooled_LOO"][1]

f = plt.figure(figsize=(5.2, 2.2), dpi=300)
W = [0.015, 0.255, 0.495, 0.765]; w = 0.21
heads = ["1  Observe", "2  Learn", "3  Multipliers", "4  Test on unseen fires"]
subs = ["VIIRS 375 m footprints,\n66 English wildfires", "Rothermel-PINN arrival\ntime, |∇T| R = 1", "$a_f$ per fuel (95 % CI);\nstandard model = 1", "median growth ratio\n(predicted / observed)"]
for k, x in enumerate(W):
    f.text(x, 0.95, heads[k], fontsize=7.2, fontweight="bold", color=ps.INK, va="top")
    f.text(x, 0.855, subs[k], fontsize=5.6, color=ps.INK2, va="top", linespacing=1.15)
for k, im in enumerate((obs, rec)):
    ax = f.add_axes([W[k], 0.10, w, 0.58]); ax.imshow(im); ax.axis("off")
f.text(0.233, 0.37, "→", fontsize=11, color=ps.INK2, ha="center", va="center")
f.text(0.473, 0.37, "→", fontsize=11, color=ps.INK2, ha="center", va="center")
ax = f.add_axes([W[2] + 0.075, 0.17, 0.155, 0.52])
y = np.arange(len(order))
for i, j in enumerate(order):
    lo, hi, m = val[1].iloc[j], val[2].iloc[j], val[0].iloc[j]
    c = CAL if hi < 1 else ps.INK3
    ax.plot([lo, hi], [i, i], color=c, lw=0.9); ax.plot(m, i, "o", ms=2.6, color=c, mec="white", mew=0.3)
ax.axvline(1, color=ps.INK2, lw=0.6, ls="--"); ax.set_xscale("log"); ax.set_xlim(0.2, 5)
ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["¼", "½", "1", "2", "4"], fontsize=5.2); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_yticks(y); ax.set_yticklabels(lab.iloc[order].values, fontsize=4.8); ax.tick_params(length=1.5, pad=1)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax = f.add_axes([W[3] + 0.03, 0.19, 0.19, 0.50])
for i, (e, name) in enumerate([(e_tr, "Training\n2012–24"), (e_ho, "Hold-out\n2025–26\n(frozen)")]):
    s, c = e["median_ratio_std"], e["median_ratio_cal"]
    ax.annotate("", xy=(i, c), xytext=(i, s), arrowprops=dict(arrowstyle="-|>", color=ps.INK2, lw=0.8, mutation_scale=6))
    ax.plot(i, s, "o", ms=4, color=STD); ax.plot(i, c, "o", ms=4, color=CAL)
    ax.text(i + 0.14, s, f"{s:.1f}×", fontsize=5.6, va="center", color=STD); ax.text(i + 0.14, c, f"{c:.1f}×", fontsize=5.6, va="center", color=CAL)
ax.axhline(1, color=ps.INK2, lw=0.6, ls="--"); ax.set_yscale("log"); ax.set_ylim(0.8, 20); ax.set_xlim(-0.4, 1.7)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Training\n2012–24", "Hold-out\n2025–26"], fontsize=5.2); ax.set_yticks([1, 3, 10])
ax.set_yticklabels(["1", "3", "10"], fontsize=5.2); ax.yaxis.set_minor_formatter(plt.NullFormatter()); ax.tick_params(length=1.5, pad=1)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.text(1.7, 1.75, "standard", color=STD, fontsize=5.4, ha="right", va="center"); ax.text(1.7, 1.35, "calibrated", color=CAL, fontsize=5.4, ha="right", va="center")
f.text(0.5, 0.012, "Bias cut about threefold on unseen fires; one global rate factor does as well, and no model beats persistence",
       fontsize=5.6, ha="center", va="bottom", color=ps.INK, style="italic")
out = os.path.join(ROOT, "Q1_MANUSCRIPT", "07_FIGURES"); os.makedirs(out, exist_ok=True)
for ext in ("png", "tiff", "pdf"):
    kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
    f.savefig(os.path.join(out, f"GraphicalAbstract.{ext}"), dpi=300, **kw)
print(Image.open(os.path.join(out, "GraphicalAbstract.png")).size)
