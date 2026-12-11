"""Small open datasets:
H3  ONS geographies for incident linkage: LSOA Dec 2021 (BFE V10 + Rural-Urban Class), OA Dec 2021 BGC (+RUC), LSOA11->LSOA21 exact-fit lookup,
    Fire and Rescue Authority Dec 2023 boundaries (BGC)
H4  WorldPop GBR: unconstrained 1 km 2000-2020; R2025A constrained 1 km 2015-2030; R2025A constrained 100 m for 2021 and 2025
F5  SoilGrids 2.0 (ISRIC) soil organic carbon 0-5/5-15/15-30 cm mean + organic carbon stock 0-30 cm, UK window, WCS
F7  COSMOS-UK daily site data (all 50+ sites, full record) via the UKCEH OGC-EDR API
W8  UK bank holidays (gov.uk API) - human-activity calendar covariate
F9  Natural England SAC England (retry via shapefile export)"""
import sys, os, json, requests; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
R = r"D:\UCL_PHD\UK_Wildfire_Database"
H3 = os.path.join(R, "05_human_exposure", "H3_census_population", "ONS_geographies")
hub = "https://hub.arcgis.com/api/download/v1/items/{}/{}?redirect=true&layers=0"
for name, iid, fmt in [("LSOA_Dec2021_EW_BFE_V10_RUC.gpkg", "309807c5cf3040348d163898228379c1", "geoPackage"),
                       ("OA_Dec2021_EW_BGC_V2_RUC.gpkg", "ba871c7913184894b9c8dece9a542dfc", "geoPackage"),
                       ("LSOA11_LSOA21_LAD22_exact_fit_lookup_EW_V3.csv", "cbfe64cc03d74af982c1afec639bafd1", "csv"),
                       ("Fire_and_Rescue_Authorities_Dec2023_EW_BGC.gpkg", "cdbdcad437fa429981df2d6e3dec2cff", "geoPackage")]:
    download(hub.format(iid, fmt), os.path.join(H3, name), "H3", timeout=900, note=f"ONS hub item {iid}")
download(hub.format("e4142658906c498fa37f0a20d3fdfcff", "shapefile"),
         os.path.join(R, "03_fuel_vegetation_soil", "F9_designations_access", "England", "SAC_England_shp.zip"), "F9", timeout=900)
# WorldPop
H4 = os.path.join(R, "05_human_exposure", "H4_WorldPop")
for alias, keep in [("wpic1km", None), ("G2_CN_POP_R25A_1km", None), ("G2_CN_POP_R25A_100m", {"2021", "2025"})]:
    for x in requests.get(f"https://hub.worldpop.org/rest/data/pop/{alias}?iso3=GBR", timeout=60).json()["data"]:
        if keep and x["popyear"] not in keep: continue
        for u in x["files"]:
            if u.endswith(".tif"):
                download(u, os.path.join(H4, alias, u.rsplit("/", 1)[1]), "H4", note=f"WorldPop {alias} {x['popyear']}")
# SoilGrids WCS (EPSG:4326 output, ~250 m)
F5 = os.path.join(R, "03_fuel_vegetation_soil", "F5_SoilGrids")
for prop, cov in [("soc", "soc_0-5cm_mean"), ("soc", "soc_5-15cm_mean"), ("soc", "soc_15-30cm_mean"), ("ocs", "ocs_0-30cm_mean")]:
    u = (f"https://maps.isric.org/mapserv?map=/map/{prop}.map&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID={cov}"
         "&FORMAT=image/tiff&SUBSET=long(-8.8,2.0)&SUBSET=lat(49.8,61.0)"
         "&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326")
    download(u, os.path.join(F5, f"SoilGrids2_{cov}_UK_epsg4326.tif"), "F5", timeout=900)
# COSMOS-UK
F7 = os.path.join(R, "03_fuel_vegetation_soil", "F7_COSMOS_UK")
locs = requests.get("https://cosmos-api.ceh.ac.uk/collections/1D/locations", timeout=60).json()
json.dump(locs, open(os.path.join(F7, "cosmos_sites_1D_locations.json"), "w"), indent=1)
params = "cosmos_vwc,precip,ta,ta_max,ta_min,rh,ws,wd,pe,swin,snow,d86_75m"
for f in locs["features"]:
    sid = f["id"]; dt = f["properties"]["datetime"]
    download(f"https://cosmos-api.ceh.ac.uk/collections/1D/locations/{sid}?datetime={dt}&parameter-name={params}&f=CSV",
             os.path.join(F7, "daily", f"COSMOS_{sid}_daily.zip"), "F7", timeout=300)  # API returns a zip holding one CSV with a metadata header
    zp = os.path.join(F7, "daily", f"COSMOS_{sid}_daily.zip")
    if os.path.exists(zp):
        import zipfile; zipfile.ZipFile(zp).extractall(os.path.join(F7, "daily"))  # read: pd.read_csv(f, skiprows=5, index_col=0).iloc[2:]  (header = parameter-id row; next 2 rows = names, units)
# Bank holidays
download("https://www.gov.uk/bank-holidays.json", os.path.join(R, "02_weather_climate", "W8_calendar_holidays", "uk_bank_holidays_govuk.json"), "W8")
print("DONE misc", flush=True)
