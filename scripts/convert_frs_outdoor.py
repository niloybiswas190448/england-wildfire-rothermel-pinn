"""D8 Home Office (MHCLG) incident-level Outdoor fires dataset, England, 2010/11 to 2025/26 (published 22 July 2026).
Combines the three period files into one table (parquet + csv.gz). No row filtering here; the wildfire definition is a separate documented step."""
import pandas as pd, os, time
from python_calamine import CalamineWorkbook
SRC = r"<RAW_DOWNLOADS>\Fire statistics incident level datasets"
OUT = r"D:\UCL_PHD\UK_Wildfire_Database\01_fire_labels\D8_FRS_incident_records\England_HomeOffice"
os.makedirs(OUT, exist_ok=True)
parts = []
for f in ["Outdoor_fires_dataset_201011_to_201617.ods", "Outdoor_fires_dataset_201718_to_202223.ods", "Outdoor_fires_dataset_202324_to_present.ods"]:
    t = time.time()
    wb = CalamineWorkbook.from_path(os.path.join(SRC, f))
    sheets = [s for s in wb.sheet_names if s not in ("Cover_sheet", "config", "Contents", "Notes")]
    for sn in sheets:
        rows = wb.get_sheet_by_name(sn).to_python()
        df = pd.DataFrame(rows[1:], columns=rows[0]); df["source_file"] = f
        parts.append(df)
        print(f, sn, len(df), round(time.time() - t), "s", flush=True)
d = pd.concat(parts, ignore_index=True)
for c in ["CALENDAR_YEAR", "MONTH_CODE", "DAY", "OUTDOOR_DAMAGE_AREA_CODE"]:
    d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
# NOTE: in the source ODS some OUTDOOR_DAMAGE_AREA_DESCRIPTION ranges were auto-converted to dates by the spreadsheet;
# keep the raw text for audit, but use OUTDOOR_DAMAGE_AREA_CODE as the authoritative damage-size field.
for c in d.columns:
    if d[c].dtype == object and c not in ("CALENDAR_YEAR", "MONTH_CODE", "DAY", "OUTDOOR_DAMAGE_AREA_CODE"):
        d[c] = d[c].map(lambda v: None if v is None else str(v))
d["date"] = pd.to_datetime(dict(year=d.CALENDAR_YEAR, month=d.MONTH_CODE, day=d.DAY), errors="coerce")
d.to_parquet(os.path.join(OUT, "outdoor_fires_england_201011_202526.parquet"), index=False)
d.to_csv(os.path.join(OUT, "outdoor_fires_england_201011_202526.csv.gz"), index=False)
print("TOTAL", len(d), "rows; date range", d.date.min(), d.date.max(), "; unparsed dates", d.date.isna().sum())
print(d.OUTDOOR_LOCATION_TYPE.value_counts().to_string())
print(d.groupby(["OUTDOOR_DAMAGE_AREA_CODE","OUTDOOR_DAMAGE_AREA_DESCRIPTION"]).size().to_string())
