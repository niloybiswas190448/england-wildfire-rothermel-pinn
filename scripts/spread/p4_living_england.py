"""P4 final fuel classes (MANUSCRIPT_PLAN section 13): Living England Phase 4 habitat -> 10 burnable UK fuel classes.

Output 08_spread_model/domains/event_<id>_fuel_le.tif (uint8, 30 m, same grid as event_<id>.tif).
'Unclassified' segments and gaps take the preliminary WorldCover/NFI class, mapped to the nearest LE class.
The class list and the Scott & Burgan mapping for the Rothermel baseline live in spread_common.FUEL_SCHEMES["le"].
"""
import os, sys
import numpy as np, pandas as pd, pyogrio, rasterio
from rasterio.features import rasterize

R = os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LE = os.path.join(R, r"03_fuel_vegetation_soil\F13_Living_England\Living_England_Habitat_Map_Phase_4.gpkg")
DOM = os.path.join(R, r"08_spread_model\domains")
MAP = {"Acid, Calcareous, Neutral Grassland": 1, "Coastal Sand Dunes": 1, "Improved Grassland": 2, "Dwarf Shrub Heath": 3,
       "Bog": 4, "Bracken": 5, "Fen, Marsh and Swamp": 6, "Scrub": 7, "Broadleaved, Mixed and Yew Woodland": 8,
       "Coniferous Woodland": 9, "Arable and Horticultural": 10, "Built-up Areas and Gardens": 0, "Water": 0,
       "Bare Sand": 0, "Bare Ground": 0, "Coastal Saltmarsh": 0}                 # 'Unclassified' -> fallback
PRELIM2LE = {0: 0, 1: 1, 2: 3, 3: 4, 4: 8, 5: 9, 6: 10}

ev = pd.read_csv(os.path.join(R, r"08_spread_model\events\events_spread.csv"))
if len(sys.argv) > 1: ev = ev[ev.event_id.isin([int(a) for a in sys.argv[1:]])]
tot = np.zeros(11)
for e in ev.itertuples():
    out = os.path.join(DOM, f"event_{e.event_id}_fuel_le.tif")
    with rasterio.open(os.path.join(DOM, f"event_{e.event_id}.tif")) as s:
        prelim = s.read(8); prof = s.profile; tr = s.transform; shape = s.shape
    g = pyogrio.read_dataframe(LE, bbox=(e.dom_x0, e.dom_y0, e.dom_x1, e.dom_y1), columns=["A_pred"])
    g = g[g.A_pred.isin(MAP)]
    le = rasterize(((geom, MAP[c]) for geom, c in zip(g.geometry, g.A_pred)), out_shape=shape, transform=tr, fill=255, dtype="uint8") \
        if len(g) else np.full(shape, 255, np.uint8)
    fb = np.vectorize(lambda v: PRELIM2LE.get(int(v), 0))(np.nan_to_num(prelim, nan=0))
    le = np.where(le == 255, fb, le).astype(np.uint8)
    prof.update(count=1, dtype="uint8", nodata=None, predictor=1)
    with rasterio.open(out, "w", **prof) as d:
        d.write(le, 1); d.set_band_description(1, "fuel_le")
    c = np.bincount(le.ravel(), minlength=11); tot += c
    print(e.event_id, e.zone, " ".join(f"{k}:{v / c.sum():.0%}" for k, v in enumerate(c) if v / c.sum() >= 0.02), flush=True)
print("ALL DOMAINS share by class:", " ".join(f"{k}:{v / tot.sum():.1%}" for k, v in enumerate(tot)))
