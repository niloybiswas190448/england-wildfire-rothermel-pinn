"""Scotland / Wales / Northern Ireland layers + deprivation + census + NFI. URLs verified by probe on 2026-12-08.
LICENCE FLAGS: Scotland Carbon & Peatland 2016 = Non-Commercial Government Licence v2 (not OGL);
DAERA (NI) protected sites = written permission needed before publishing maps."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
R = r"D:\UCL_PHD\UK_Wildfire_Database"
HUB = "https://hub.arcgis.com/api/download/v1/items/{}/{}?redirect=true&layers=0"
WFS = "https://datamap.gov.wales/geoserver/ows?service=WFS&version=1.0.0&request=GetFeature&typeName={}&outputFormat=SHAPE-ZIP"
P = lambda *a: os.path.join(R, *a)
jobs = [
 # --- fire labels
 ("D8", "https://external-doc-library.s3.eu-west-2.amazonaws.com/PROD/FRIS2025-2026FiresDataset2009-2010to2025-2026.xlsx", P("01_fire_labels","D8_FRS_incident_records","Scotland_SFRS","SFRS_FiresDataset_2009-10_to_2025-26.xlsx")),
 ("D8", "https://external-doc-library.s3.eu-west-2.amazonaws.com/PROD/firesbydatazone20092010-20172018.csv", P("01_fire_labels","D8_FRS_incident_records","Scotland_SFRS","SFRS_fires_by_datazone_2009-10_to_2017-18.csv")),
 ("D11", HUB.format("98887e31076746d4a3c5cdbedf1864f5","geoPackage"), P("01_fire_labels","D11_NatureScot_wildfire_muirburn","Scottish_Wildfire_and_Muirburn_Extents.gpkg")),
 ("D11", HUB.format("721ba29fa18f4f32b8db557c702aa2cc","geoPackage"), P("01_fire_labels","D11_NatureScot_wildfire_muirburn","Cairngorms_Wildfire_Extents_2026.gpkg")),
 # --- peat
 ("F4", HUB.format("171df29c8c5b45a9b93438a3bc5700c6","shapefile"), P("03_fuel_vegetation_soil","F4_peat_maps","Scotland","Carbon_and_Peatland_2016_NCGL.zip")),
 ("F4", WFS.format("geonode:peatlands_of_wales_scg8"), P("03_fuel_vegetation_soil","F4_peat_maps","Wales","peatlands_of_wales_scg8.zip")),
 ("F4", WFS.format("geonode:peatlands_of_wales_zx"), P("03_fuel_vegetation_soil","F4_peat_maps","Wales","peatlands_of_wales_zx.zip")),
 ("F4", HUB.format("bfce8670bbd74e4b9df494bd33128b01","shapefile"), P("03_fuel_vegetation_soil","F4_peat_maps","NorthernIreland","NI_Priority_Habitats_Peatland.zip")),
 ("F4", HUB.format("3aea53c16c9548c5a66406d4359069a8","shapefile"), P("03_fuel_vegetation_soil","F4_peat_maps","NorthernIreland","NI_Priority_Habitats_Heathland.zip")),
 # --- designations / access
 ("F9", HUB.format("b243da0bc2164849b80f9c8b347edd18","geoPackage"), P("03_fuel_vegetation_soil","F9_designations_access","Scotland","SSSI_Scotland.gpkg")),
 ("F9", HUB.format("7e07a1bb1e294d109c40d2327e3c316d","geoPackage"), P("03_fuel_vegetation_soil","F9_designations_access","Scotland","SAC_Scotland.gpkg")),
 ("F9", HUB.format("bc43e7d54a9a49c1a5e72d00a8b7c84e","geoPackage"), P("03_fuel_vegetation_soil","F9_designations_access","Scotland","SPA_Scotland.gpkg")),
 ("F9", HUB.format("6679cd5bc96c4c0ea41fde13ee89b9db","geoPackage"), P("03_fuel_vegetation_soil","F9_designations_access","Scotland","Wild_Land_Areas_2014.gpkg")),
 ("F9", "https://maps.gov.scot/ATOM/shapefiles/SG_CairngormsNationalPark_2010.zip", P("03_fuel_vegetation_soil","F9_designations_access","Scotland","SG_CairngormsNationalPark_2010.zip")),
 ("F9", "https://maps.gov.scot/ATOM/shapefiles/SG_LochLomondTrossachsNationalPark_2002.zip", P("03_fuel_vegetation_soil","F9_designations_access","Scotland","SG_LochLomondTrossachsNationalPark_2002.zip")),
] + [("F9", WFS.format(f"inspire-nrw:{l}"), P("03_fuel_vegetation_soil","F9_designations_access","Wales",f"{l}.zip")) for l in
     ["NRW_SSSI","NRW_SAC","NRW_SPA","NRW_NATIONAL_PARK","NRW_OPEN_COUNTRY_2014","NRW_COMMON_LAND_2014","NRW_OTHER_STATUTORY_LAND_2014","NRW_PUBLIC_FOREST_2014","NRW_OTHER_DEDICATED_LAND"]] + [
 ("F9", "https://www.daera-ni.gov.uk/sites/default/files/publications/daera/ASSI%20-%20British%20National%20Grid_5.zip", P("03_fuel_vegetation_soil","F9_designations_access","NorthernIreland","ASSI_BNG.zip")),
 ("F9", "https://www.daera-ni.gov.uk/sites/default/files/publications/daera/Special%20Areas%20of%20Conservation%20-%20British%20National%20Grid_1.zip", P("03_fuel_vegetation_soil","F9_designations_access","NorthernIreland","SAC_BNG.zip")),
 ("F9", "https://www.daera-ni.gov.uk/sites/default/files/publications/daera/Special%20Protected%20Areas%20-%20British%20National%20Grid_1.zip", P("03_fuel_vegetation_soil","F9_designations_access","NorthernIreland","SPA_BNG.zip")),
 # --- deprivation (H5)
 ("H5", "https://assets.publishing.service.gov.uk/media/691ded56d140bbbaa59a2a7d/File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv", P("05_human_exposure","H5_deprivation_indices","England","File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv")),
 ("H5", "https://assets.publishing.service.gov.uk/media/5dc407b440f0b6379a7acc8d/File_7_-_All_IoD2019_Scores__Ranks__Deciles_and_Population_Denominators_3.csv", P("05_human_exposure","H5_deprivation_indices","England","File_7_IoD2019_All_Scores_Ranks_Deciles.csv")),
 ("H5", "https://maps.gov.scot/ATOM/shapefiles/SG_SIMD_2020.zip", P("05_human_exposure","H5_deprivation_indices","Scotland","SG_SIMD_2020_with_DZ2011.zip")),
 ("H5", WFS.format("geonode:wimd2025_overall"), P("05_human_exposure","H5_deprivation_indices","Wales","wimd2025_overall.zip")),
 ("H5", WFS.format("inspire-wg:wimd2019_overall"), P("05_human_exposure","H5_deprivation_indices","Wales","wimd2019_overall.zip")),
 ("H5", "https://www.nisra.gov.uk/files/nisra/publications/NIMDM17_SOAresults.xls", P("05_human_exposure","H5_deprivation_indices","NorthernIreland","NIMDM17_SOAresults.xls")),
 ("H5", "https://www.nisra.gov.uk/files/nisra/publications/SOA2011_Esri_Shapefile_0.zip", P("05_human_exposure","H5_deprivation_indices","NorthernIreland","SOA2011_Esri_Shapefile.zip")),
 # --- census (H3)
 ("H3", "https://www.nomisweb.co.uk/output/census/2021/census2021-ts001.zip", P("05_human_exposure","H3_census_population","EnglandWales","census2021-ts001.zip")),
 ("H3", HUB.format("ba871c7913184894b9c8dece9a542dfc","shapefile"), P("05_human_exposure","H3_census_population","ONS_geographies","OA_Dec2021_EW_BGC_V2_RUC_shp.zip")),
 ("H3", "https://www.scotlandscensus.gov.uk/media/zz85kfinmf97whklasd98gfkadft5hj4f_Topic2H_20241120_1747/Census-2022-Output-Area-v1.zip", P("05_human_exposure","H3_census_population","Scotland","Census-2022-Output-Area-v1.zip")),
 ("H3", "https://www.nrscotland.gov.uk/media/xyvbbitq/output-area-2022-eor.zip", P("05_human_exposure","H3_census_population","Scotland","output-area-2022-eor.zip")),
 ("H3", "https://maps.gov.scot/ATOM/shapefiles/SG_DataZoneBdry_2022.zip", P("05_human_exposure","H3_census_population","Scotland","SG_DataZoneBdry_2022.zip")),
 ("H3", "https://www.nisra.gov.uk/files/nisra/publications/geography-dz2021-esri-shapefile.zip", P("05_human_exposure","H3_census_population","NorthernIreland","geography-dz2021-esri-shapefile.zip")),
 ("H3", "https://www.nisra.gov.uk/system/files/statistics/census-2021-ms-a01.xlsx", P("05_human_exposure","H3_census_population","NorthernIreland","census-2021-ms-a01.xlsx")),
 # --- woodland (F12)
 ("F12", HUB.format("2620d81bd55846b295d980020574e042","shapefile"), P("03_fuel_vegetation_soil","F12_NFI_woodland","NFI_GB_2025_shp.zip")),
]
for did, url, dest in jobs:
    download(url, dest, did, retries=10, timeout=900)
print("DONE devolved", flush=True)
