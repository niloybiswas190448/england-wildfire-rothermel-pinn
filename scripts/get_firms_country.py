"""D3 NASA FIRMS standard (science-quality) active-fire archive, UK country files (no MAP_KEY needed).
MODIS C6.1 2000-2025; VIIRS S-NPP 375 m 2012-2025; VIIRS NOAA-20 375 m 2018-2025.
2026 and NOAA-21 are covered by the user's existing archive+NRT downloads (the raw downloads folder, DL_FIRE_*)."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
R = r"D:\UCL_PHD\UK_Wildfire_Database\01_fire_labels\D3_FIRMS_active_fire\country_annual"
for prod, y0 in [("modis", 2000), ("viirs-snpp", 2012), ("viirs-jpss1", 2018)]:
    for y in range(y0, 2026):
        download(f"https://firms.modaps.eosdis.nasa.gov/data/country/{prod}/{y}/{prod}_{y}_United_Kingdom.csv",
                 os.path.join(R, prod, f"{prod}_{y}_United_Kingdom.csv"), "D3")
print("DONE firms", flush=True)
