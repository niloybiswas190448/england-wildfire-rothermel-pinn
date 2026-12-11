"""England environmental layers:
F4  England Peat Map (Natural England 2025): all layers except the 5.9 GB extent-probability raster (remote-zip selective extract)
F9  Natural England designations + CRoW access/open country (ArcGIS Hub GeoPackage export, EPSG:27700)
T1  EA LIDAR Composite DTM 2022 at 10 m (single England-wide product; 1 m tiles to be fetched per fire event later)"""
import sys, os, subprocess; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
R = r"D:\UCL_PHD\UK_Wildfire_Database"
F9 = os.path.join(R, "03_fuel_vegetation_soil", "F9_designations_access", "England")
ne = {
 "SSSI_England": "f10cbb4425154bfda349ccf493487a80",
 "SAC_England": "e4142658906c498fa37f0a20d3fdfcff",
 "SPA_England": "e6ee43be14554663b0a80bb42aa4e671",
 "National_Parks_England": "d333c7529754444894e2d7f5044d1bbf",
 "National_Landscapes_AONB_England": "6f2ad07d91304ad79cdecd52489d5046",
 "National_Nature_Reserves_England": "ab7bfd86f5b347df8d47fc9bfab80caf",
 "CRoW_Access_Layer_England": "6ce15f2cd06c4536983d315694dad16b",
 "CRoW_S4_Conclusive_Open_Country": "e5334828882a4c6d8c3d91b88174c993",
 "CRoW_S4_Registered_Common_Land": "ff36e9f102084762a12a81da38dbd25a",
 "National_Trails_England": "6a67e9afbcb646549be437fbff12d6ed",
 "Ancient_Woodland_England": "a14064ca50e242c4a92d020764a6d9df",
}
for name, iid in ne.items():
    download(f"https://hub.arcgis.com/api/download/v1/items/{iid}/geoPackage?redirect=true&layers=0",
             os.path.join(F9, f"{name}.gpkg"), "F9", timeout=900, note=f"Natural England hub item {iid}")
download("https://environment.data.gov.uk/api/file/download?fileDataSetId=ac3682a1-1ead-4478-8a2d-d8402ef9ead0&fileName=LIDAR_Composite_10m_DTM_2022.zip",
         os.path.join(R, "04_terrain", "T1_EA_LiDAR", "LIDAR_Composite_10m_DTM_2022.zip"), "T1", timeout=900)
subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "remote_zip.py"),
    "https://s3.eu-west-1.amazonaws.com/data.defra.gov.uk/Natural_England/Geology_Soils/England_Peat_Map_NE/England_Peat_Map_NE_ESRI_File_GDB.zip",
    os.path.join(R, "03_fuel_vegetation_soil", "F4_peat_maps", "England"),
    "--exclude", r"Extent Probability/.*\.tif$", "--id", "F4"])
print("DONE england_env", flush=True)
