# Input data quality (tier A/A+ fires)

Fires checked: 66; failed to load: 0

## Missing values (share of cells / hours; mean and worst fire)

| Input | Mean missing | Worst fire | How the model handles it |
|---|---|---|---|
| dem_m | 0.00% | 0.00% | NaN -> domain mean before gradients (sea/estuary cells only) |
| slope_deg | 0.00% | 0.00% |  |
| aspect_deg | 0.00% | 0.00% |  |
| worldcover | 0.00% | 0.00% |  |
| canopy_h_m | 4.27% | 32.03% | descriptor only (not a model input); NaN ignored |
| peat_depth | 76.76% | 100.00% | NaN = outside mapped peat -> 0 (not missing) |
| nfi_type | 0.00% | 0.00% |  |
| fuel_prelim | 0.00% | 0.00% | Living England 'Unclassified' / gaps -> WorldCover+NFI class; non-burnable = 0 |
| wind_Se_u | 0.96% | 2.40% | NaN (solid terrain cells) -> identity (ERA5 wind unchanged) |
| wind_Se_v | 0.96% | 2.40% | NaN (solid terrain cells) -> identity (ERA5 wind unchanged) |
| wind_Se_w | 0.96% | 2.40% | NaN (solid terrain cells) -> identity (ERA5 wind unchanged) |
| wind_Sn_u | 0.96% | 2.40% | NaN (solid terrain cells) -> identity (ERA5 wind unchanged) |
| wind_Sn_v | 0.96% | 2.40% | NaN (solid terrain cells) -> identity (ERA5 wind unchanged) |
| wind_Sn_w | 0.96% | 2.40% | NaN (solid terrain cells) -> identity (ERA5 wind unchanged) |
| fuel_le | 0.00% | 0.00% | Living England 'Unclassified' / gaps -> WorldCover+NFI class; non-burnable = 0 |
| haduk_rain_days (days of 30/7) | 5.91 | 30 | covariate set to NaN if > 5 days missing |
| haduk_tmax_days (days of 30/7) | 1.38 | 7 | covariate set to NaN if > 5 days missing |
| ERA5-Land forcing hours | 0 missing of 7751 | 0 | hourly series linearly interpolated in time; rows with NaN dropped |

## Physical range checks (share of values outside the plausible range)

| Variable | Range | Fires with any | Worst share | Observed min-max |
|---|---|---|---|---|
| dem_m | -5 to 1000 | 7 | 0.28% | -12.4 to 579.2 |
| slope_deg | 0 to 60 | 0 | 0.00% | 0.0 to 50.4 |
| canopy_h_m | 0 to 45 | 0 | 0.00% | 0.0 to 35.7 |
| peat_depth | 0 to 1000 | 0 | 0.00% | 10.0 to 726.1 |
| ws10_ms | 0 to 25 | 0 | 0.00% | 0.1 to 15.5 |
| t2m_c | -15 to 38 | 0 | 0.00% | -4.1 to 35.0 |
| rh_pct | 5 to 100 | 0 | 0.00% | 18.6 to 99.9 |
| emc_pct | 2 to 35 | 0 | 0.00% | 3.8 to 27.1 |
| speedup | 0.2 to 3.0 | 31 | 0.80% | 0.0 to 1.8 |

ERA5-Land forcing cell (nearest land cell) to fire centre: median 3.2 km, max 7.4 km (ERA5-Land grid ≈ 9 km; coastal fires use the nearest land cell).
HadUK-Grid ends in 2025: antecedent rain/temperature are NaN for the 13 fires without full coverage.
DEM below -5 m: 7 fires, ≤ 0.28% of cells (pits/estuary artefacts; negligible). CFD speed-up < 0.2 or > 3: ≤ 0.80% of cells (sheltered lee cells next to terrain).

Duplicate detections: 0. Fires with a mapped perimeter: 29.
Canopy height (ETH 2020) on heather/bog cells: median of fire medians 8.2 m; share > 3 m: median 98% -> canopy height is unreliable on moorland and is not used.
Non-burnable share inside the burned envelope: median 1.0%, max 65.0%.

## Covariate completeness

| Covariate | Missing fires |
|---|---|
| year | 0 |
| month | 0 |
| doy | 0 |
| duration_h | 0 |
| n_overpasses | 0 |
| n_detections | 0 |
| envelope_ha | 0 |
| elev_mean_m | 0 |
| relief_m | 0 |
| slope_mean_deg | 0 |
| slope_p90_deg | 0 |
| canopy_mean_m | 0 |
| peat_share | 0 |
| cfd_speedup_mean | 0 |
| cfd_speedup_cv | 0 |
| ws_mean_ms | 0 |
| ws_max_ms | 0 |
| wind_steadiness | 0 |
| t2m_mean_c | 0 |
| rh_min_pct | 0 |
| emc_mean_pct | 0 |
| emc_min_pct | 0 |
| share_non-burnable | 0 |
| share_semi-natural_grassland | 0 |
| share_improved_grassland | 0 |
| share_heather | 0 |
| share_bog | 0 |
| share_bracken | 0 |
| share_fen_marsh_swamp | 0 |
| share_scrub | 0 |
| share_arable | 0 |
| share_woodland | 0 |
| rain_30d_mm | 13 |
| dry_days_30d | 13 |
| tasmax_7d_c | 13 |
