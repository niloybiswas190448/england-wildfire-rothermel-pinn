# Calibrating Rothermel spread for English wildfires from VIIRS active fires

Code, model inputs, model outputs and a reproducibility notebook for the study *Standard fuel models over-predict the satellite-observed growth of English wildfires* by **Niloy Biswas** (Urban and Rural Planning Discipline, Khulna University, Bangladesh) and **Bayes Ahmed** (Department of Risk and Disaster Reduction, University College London). The manuscript is in preparation for *Environmental Modelling & Software*; citation details will be added on publication, and `CITATION.cff` gives the current citation for this repository.

A physics-informed neural network (PINN) built around Rothermel's surface spread model learns fuel-class, wind and slope multipliers from VIIRS 375 m active-fire detections of English fires. Multipliers pooled over training fires are then used in a minimum-travel-time forecast of 24–72 h growth and tested on fires the model has never seen, including a frozen temporal hold-out (2025–2026).

## Start here

Open **[`notebooks/England_wildfire_spread_reproducibility.ipynb`](notebooks/England_wildfire_spread_reproducibility.ipynb)**. It is stored with its outputs, so it can be read on GitHub without running anything. Each section explains one step of the study, runs or loads it, and checks the result against the stored outputs.

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter lab notebooks/England_wildfire_spread_reproducibility.ipynb
```

## Levels of reproduction

| Level | What it reproduces | Time | Needs |
|---|---|---|---|
| 1 | All tables, endpoints and diagnostics, from the stored model outputs | minutes | this repository |
| 2 | Forecasts of any fire (standard, calibrated, global rescaling, persistence), re-run and re-scored | seconds per fire | this repository |
| 3 | PINN training of any fire, pooling, and every analysis script | 3–4 min per fire; hours in total | this repository |
| 4 | Pre-processing from raw data (fire events, 30 m domains, fuels, terrain wind, wind verification) | hours | raw downloads (`scripts/`), some need free accounts |

The notebook runs levels 1 and 2 by default, plus a short PINN run on one fire. Levels 3 and 4 are listed as commands in its last section.

## Repository layout

The layout mirrors the project folder, so the scripts run unchanged.

| Path | Content |
|---|---|
| `notebooks/` | Reproducibility notebook (executed) |
| `scripts/spread/` | Model and analysis code: pre-processing `p1`–`p6`, Rothermel `rothermel.py`, PINN `m3_pinn.py`, minimum-travel-time forecast `m4_mtt_baseline.py`, pooled forecasts `m5`, analyses `a1`–`a7`, wind verification `v1`, batch runner `run_batch.py` |
| `scripts/spread/post_hoc/` | Post hoc one-parameter global-rescaling control (not part of the frozen analysis) |
| `scripts/` | Data-acquisition scripts (provenance). Written for the original folder layout: edit the root constant at the top before use |
| `08_spread_model/events/` | Fire table (118 English fires, tiers A+/A/B, hold-out flag) and observations (`observations.gpkg`: VIIRS footprints, independent perimeters) |
| `08_spread_model/domains/` | 30 m British National Grid stack per fire (DEM, slope, aspect, WorldCover, canopy height, peat, NFI, fuel) and Living England fuel classes (`*_fuel_le.tif`) |
| `08_spread_model/wind/` | Terrain wind response per fire (mass-consistent solver; speed-up basis for easterly and northerly flow) |
| `02_weather_climate/W1_ERA5_Land/hourly_event_windows/` | ERA5-Land hourly fields for the fire periods (England window) |
| `08_spread_model/pinn_le*/`, `baselines_le*/` | Model outputs: arrival-time rasters, per-fire metrics and learned parameters (main run; `_alt` alternative fuel crosswalk; `_uniformwind` wind ablation) |
| `08_spread_model/results/` | All result files: hold-out freeze and test, endpoints, generalisation, sensitivity, wind verification, post hoc control |

## Frozen hold-out and code integrity

The configuration, pooled parameters, conformal thresholds, hold-out fire list and SHA-256 hashes of 19 scripts and the fire table were frozen at 2026-12-10 09:45 UTC (`08_spread_model/results/holdout/FREEZE.json`), before the 23 hold-out fires were opened. The test was run once.

The repository copies differ from the frozen files only in file paths: the hard-coded project root became `WILDFIRE_ROOT` (default: the repository root), and seven Windows-only paths now use forward slashes. Every changed line is listed in `scripts/spread/REPOSITORY_PATH_PATCH.json`. The notebook reverses these lines and checks all 20 hashes against the freeze record. `.gitattributes` stores files byte for byte, so line endings do not change the hashes.

## Data sources and licences

Code: MIT licence (`LICENSE`). Derived data and model outputs: CC BY 4.0, subject to the terms of the upstream sources listed in `DATA_LICENSE.md`, which must be acknowledged when the data are reused.

## Environment

Tested on Windows 11 with Python 3.14 (CPU only); package versions are pinned in `requirements.txt`. Results do not depend on a GPU. Random seeds are fixed (`SEED = 20261211` for resampling; seed 0 for the networks).
