"""D7 Copernicus EMS Rapid Mapping: all wildfire activations in the United Kingdom (API query, not only the user's xlsx list).
Downloads every product zip (FEP first estimate, DEL delineation, GRA grading, monitoring) + activation JSON metadata."""
import sys, os, json, requests; sys.path.insert(0, os.path.dirname(__file__))
from dl import download
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\01_fire_labels\D7_CEMS_rapid_mapping"
API = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations/"
info, url = [], API.replace("public-activations/", "public-activations-info/") + "?limit=100"
while url:
    d = requests.get(url, timeout=60).json(); info += d["results"]; url = d.get("next")
print("total activations in API:", len(info))
codes = [a["code"] for a in info if any("United Kingdom" in c for c in a.get("countries", [])) and a.get("category") == "Wildfire"]
uk = [requests.get(API, params={"code": c}, timeout=60).json()["results"][0] for c in codes]
print("UK wildfire activations:", [(a["code"], a["name"], a["eventTime"][:10]) for a in uk])
json.dump(uk, open(os.path.join(OUT, "uk_wildfire_activations_api.json"), "w"), indent=1)
for a in uk:
    for aoi in a["aois"]:
        for p in aoi["products"]:
            if p.get("downloadPath"):
                fn = p["downloadPath"].rsplit("/", 1)[1]
                download(p["downloadPath"], os.path.join(OUT, a["code"], fn), "D7", note=f"{a['name']} {p['type']} monitoring={p.get('monitoringNumber')}")
print("DONE ems")
