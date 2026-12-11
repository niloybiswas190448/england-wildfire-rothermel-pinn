# Covariate screening and drivers (training fires) (pooled forecast from the interim run)

Covariates: 33 (canopy height excluded as unreliable on moorland). Fires: 66 (all tier A/A+).

## Highly correlated pairs (|Spearman ρ| ≥ 0.7)

- Min. relative humidity ~ Fuel moisture (EMC), min: ρ = +1.00
- Month ~ Day of year: ρ = +0.99
- Mean slope (°) ~ Slope p90 (°): ρ = +0.98
- Relief p95-p5 (m) ~ Mean slope (°): ρ = +0.93
- Slope p90 (°) ~ CFD speed-up, CV: ρ = +0.89
- Elevation (m) ~ Relief p95-p5 (m): ρ = +0.88
- Mean slope (°) ~ CFD speed-up, CV: ρ = +0.87
- Air temperature ~ Max. temp., 7 d before: ρ = +0.87
- Relief p95-p5 (m) ~ Slope p90 (°): ρ = +0.87
- Rain, 30 d before ~ Dry days, 30 d before: ρ = -0.87
- Min. relative humidity ~ Fuel moisture (EMC), mean: ρ = +0.84
- Fuel moisture (EMC), mean ~ Fuel moisture (EMC), min: ρ = +0.83
- Elevation (m) ~ Mean slope (°): ρ = +0.83
- Wind speed, mean ~ Wind speed, max: ρ = +0.77
- Elevation (m) ~ Slope p90 (°): ρ = +0.76
- Relief p95-p5 (m) ~ CFD speed-up, CV: ρ = +0.74
- Mean slope (°) ~ Arable share: ρ = -0.73
- CFD speed-up, mean ~ CFD speed-up, CV: ρ = -0.72
- Duration (h) ~ VIIRS overpasses: ρ = +0.71

## Selection (priority order, one per correlated cluster, then VIF < 5)

- dropped CFD speed-up, CV: |rho|>=0.7 with Relief p95-p5 (m)
- dropped Month: |rho|>=0.7 with Day of year
- dropped VIIRS overpasses: |rho|>=0.7 with Duration (h)
- dropped Elevation (m): |rho|>=0.7 with Relief p95-p5 (m)
- dropped Mean slope (°): |rho|>=0.7 with Relief p95-p5 (m)
- dropped Slope p90 (°): |rho|>=0.7 with Relief p95-p5 (m)
- dropped Wind speed, max: |rho|>=0.7 with Wind speed, mean
- dropped Air temperature: |rho|>=0.7 with Max. temp., 7 d before
- dropped Min. relative humidity: |rho|>=0.7 with Fuel moisture (EMC), mean
- dropped Fuel moisture (EMC), min: |rho|>=0.7 with Fuel moisture (EMC), mean
- dropped Dry days, 30 d before: |rho|>=0.7 with Rain, 30 d before
- dropped Arable share: VIF 8.3
- dropped Relief p95-p5 (m): VIF 6.0

Retained (20): Fuel moisture (EMC), mean, Wind speed, mean, Heather share, Bog share, Semi-natural grass share, Bracken share, Woodland share, Improved grass share, Peat share, Rain, 30 d before, Max. temp., 7 d before, Wind steadiness, Burned envelope (ha), Duration (h), Day of year, Year, CFD speed-up, mean, VIIRS detections, Fen/marsh share, Scrub share; max VIF 4.8.

## Associations with FDR q < 0.10

| Outcome | Covariate | n | ρ [95 % CI] | q |
|---|---|---|---|---|
| log wind multiplier c_w | Peat share | 25 | -0.75 [-0.89, -0.48] | 0.000 |
| log wind multiplier c_w | Heather share | 25 | -0.61 [-0.82, -0.26] | 0.012 |
| log wind multiplier c_w | Improved grass share | 25 | +0.52 [+0.13, +0.77] | 0.053 |
