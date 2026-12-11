"""FIGURE_MANIFEST/provenance.md: for each figure the script, the inputs (data products of the pipeline, never edited here),
the plotted-data file, the latest render time and its status. Inputs are listed by role; licences follow the data register.
"""
import os, json
import pandas as pd
import pubstyle as ps

SRC = {
    "events": "08_spread_model/events/events_spread.csv (fire events built from VIIRS 375 m active fire detections, NASA FIRMS; figures use tier A/A+)",
    "obs": "08_spread_model/events/observations.gpkg (VIIRS detections with scan × track; perimeters: EFFIS burnt areas, Copernicus EMS)",
    "cov": "08_spread_model/results/event_covariates.csv (fire-level descriptors: ERA5-Land hourly fire-period weather, HadUK-Grid 30-day antecedent weather, Copernicus DEM GLO-30, Living England, Natural England peaty-soil depth, CFD wind; p6_qc_covariates.py)",
    "metrics": "08_spread_model/pinn_le/metrics.jsonl (+ metrics_interim for the pooled forecast while the batch runs)",
    "pinn": "08_spread_model/pinn_le/event_*_recon_pinn_rothermel_s0_arrival_h.tif",
    "sb": "08_spread_model/baselines_le/event_*_forecast_mtt_rothermel_SB_arrival_h.tif",
    "gen": "08_spread_model/results/generalisation/ (cv_metrics.jsonl, sens_*.json, sens_map_*.npz, unc_*.npz, sobol_point_ros.csv; a4_generalisation.py)",
    "fuel": "Living England habitat map (Natural England) → 11 fuel classes (scripts/spread/p4_living_england.py mapping)",
    "nat": "FIGURE_DATA/national/national_{dem,slope,peat,fuel}_250m.tif (prep_national_layers.py, from Copernicus DEM GLO-30, Natural England peaty-soil depth, Living England)",
    "clim": "HadUK-Grid 1 km monthly rainfall, tasmax, sfcWind 2001–2025 (Met Office, OGL)",
    "wind": "08_spread_model/results/wind_verification/ (v1_midas_wind.py: station-centred mass-consistent wind, ERA5-Land event windows 2012-2024)",
    "midas": "02_weather_climate/W4_MIDAS_Open/hourly_weather (Met Office MIDAS Open hourly wind, OGL)",
    "bnd": "00_boundaries/Countries_December_2024_Boundaries_UK_BGC.gpkg (ONS, OGL); FirEUrisk land mask for Europe",
}
FIG = {
    "Fig01_correlation_structure": ("fig_correlation_suite.py", ["cov", "events"], "fig01_correlation_pairs"),
    "Fig02_correlation_network": ("fig_correlation_suite.py", ["cov", "events"], "fig02_network_edges"),
    "Fig03_nonlinear_dependence": ("fig_correlation_suite.py --outcomes", ["cov", "metrics", "events"], "fig03_nonlinear_stats"),
    "Fig04_inference_summary": ("fig_correlation_suite.py --outcomes", ["cov", "metrics", "events"], "fig04_outcome_descriptor_tests"),
    "Fig05_study_area": ("fig_maps.py 5", ["nat", "bnd"], None),
    "Fig06_environment": ("fig_maps.py 6", ["nat", "fuel", "clim", "bnd"], "fig06_layer_summary"),
    "Fig07_event_distribution": ("fig_maps.py 7", ["events", "obs", "bnd"], "fig07_events"),
    "Fig08_spread_progression": ("fig_progression_errors.py 8", ["events", "obs", "pinn", "fuel"], "fig08_fires"),
    "Fig09_forecast_error_maps": ("fig_progression_errors.py 9", ["events", "obs", "sb", "gen"], "fig09_error_classes"),
    "Fig10_performance_dashboard": ("fig_performance.py", ["metrics", "events"], "fig10_paired_tests"),
    "Fig11_observed_vs_predicted": ("fig_performance.py", ["metrics", "obs", "events"], "fig11_bland_altman"),
    "Fig12_cv_design": ("fig_generalisation.py 12", ["gen", "events", "bnd"], None),
    "Fig13_cv_performance": ("fig_generalisation.py 13", ["gen", "metrics"], "fig13_cv_gain_vs_SB"),
    "Fig14_generalisation_gap": ("fig_generalisation.py 14", ["gen", "metrics", "events"], "fig14_generalisation_gap"),
    "Fig15_oat_morris": ("fig_generalisation.py 15", ["gen"], "fig15_morris_oat"),
    "Fig16_sobol_spatial_sensitivity": ("fig_generalisation.py 16", ["gen", "obs"], "fig16_sobol_point_ros"),
    "Fig17_parameter_uncertainty": ("fig_generalisation.py 17", ["gen"], "fig17_reliability"),
    "Fig18_method_schematic": ("fig_schematic.py", ["events", "obs", "fuel", "nat"], None),
    "Fig19_wind_verification": ("fig_wind_verification.py", ["wind", "midas"], "fig19_wind_verification"),
    "Fig20_fuel_parameters": ("fig_fuel_parameters.py", ["metrics", "pinn"], "fig20_fuel_parameters"),
    "FigS1_residual_morans_I": ("fig_generalisation.py S1", ["gen", "metrics", "events", "bnd"], "figS1_morans_I"),
}
man = [json.loads(l) for l in open(os.path.join(ps.PF, "FIGURE_MANIFEST", "manifest.jsonl"), encoding="utf-8")]
last = {}
for r in man:
    if "files" in r: last[r["figure"]] = r["time_utc"]
qc = pd.read_csv(os.path.join(ps.PF, "FIGURE_MANIFEST", "export_qc.csv")).set_index("figure") if os.path.exists(
    os.path.join(ps.PF, "FIGURE_MANIFEST", "export_qc.csv")) else pd.DataFrame()
L = ["# Figure provenance", "", "Inputs are read-only products of the modelling pipeline; figure scripts never write to them.", "",
     "## Input datasets", ""] + [f"- **{k}**: {v}" for k, v in SRC.items()] + ["", "## Figures", "",
     "| Figure | Script | Inputs | Plotted data | Last render (UTC) | Export QC |", "|---|---|---|---|---|---|"]
for f, (sc, ins, dat) in FIG.items():
    ok = ("pass" if bool(qc.loc[f, "all_ok"]) else "FAIL") if f in qc.index else "–"
    L.append(f"| {f} | `{sc}` | {', '.join(ins)} | {('FIGURE_DATA/' + dat + '.csv') if dat else '–'} | {last.get(f, 'not rendered')} | {ok} |")
open(os.path.join(ps.PF, "FIGURE_MANIFEST", "provenance.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("provenance:", sum(f in last for f in FIG), "of", len(FIG), "figures rendered")
