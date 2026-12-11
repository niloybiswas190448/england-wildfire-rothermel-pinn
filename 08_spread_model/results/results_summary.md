# Spread paper results (train events; Living England fuels; unit = fire event)

## Skill (mean, 95 % event-bootstrap CI)

| Task | Model | n | Burned Sørensen | Hit rate | Early rate | False alarm, median ha |
|---|---|---|---|---|---|---|
| forecast | Data-only network (no physics) | 43 | 0.34 [0.29, 0.39] | 0.93 | 0.72 | 1231 |
| forecast | Standard Rothermel (Scott & Burgan) | 43 | 0.60 [0.52, 0.67] | 0.91 | 0.69 | 85 |
| forecast | PINN-calibrated Rothermel (pooled, leave-one-fire-out) | 43 | 0.75 [0.70, 0.80] | 0.88 | 0.66 | 0 |
| recon | Data-only network (no physics) | 43 | 0.65 [0.62, 0.68] | 0.94 | 0.57 | 0 |
| recon | Standard Rothermel (Scott & Burgan) | 43 | 0.49 [0.44, 0.55] | 0.78 | 0.58 | 41 |
| recon | Rothermel-PINN (fitted to this fire) | 43 | 0.60 [0.57, 0.64] | 0.94 | 0.52 | 0 |

## Paired comparisons (A minus B, burned Sørensen)

| Task | A | B | Zone | n | Diff [95 % CI] | Wilcoxon p | A wins |
|---|---|---|---|---|---|---|---|
| forecast | mtt_rothermel_pinn_pooled_LOO | mtt_rothermel_SB | all | 39 | +0.150 [+0.110, +0.193] | 1.24e-07 | 36/39 |
| forecast | mtt_rothermel_pinn_pooled_LOO | mtt_rothermel_SB | lowland | 30 | +0.162 [+0.114, +0.210] | 4.23e-06 | 27/30 |
| forecast | mtt_rothermel_pinn_pooled_LOO | mtt_rothermel_SB | upland | 9 | +0.108 [+0.042, +0.190] | 0.00391 | 9/9 |
| forecast | mtt_rothermel_pinn_pooled_LOO | dataonly | all | 39 | +0.408 [+0.356, +0.463] | 3.64e-12 | 39/39 |
| forecast | mtt_rothermel_pinn_pooled_LOO | dataonly | lowland | 30 | +0.439 [+0.381, +0.500] | 1.86e-09 | 30/30 |
| forecast | mtt_rothermel_pinn_pooled_LOO | dataonly | upland | 9 | +0.305 [+0.245, +0.373] | 0.00391 | 9/9 |
| forecast | mtt_rothermel_SB | dataonly | all | 39 | +0.258 [+0.179, +0.336] | 1.45e-07 | 33/39 |
| forecast | mtt_rothermel_SB | dataonly | lowland | 30 | +0.277 [+0.185, +0.370] | 1.99e-06 | 26/30 |
| forecast | mtt_rothermel_SB | dataonly | upland | 9 | +0.197 [+0.060, +0.331] | 0.0391 | 7/9 |
| recon | pinn_rothermel | mtt_rothermel_SB | all | 42 | +0.112 [+0.056, +0.165] | 0.000194 | 34/42 |
| recon | pinn_rothermel | mtt_rothermel_SB | lowland | 33 | +0.120 [+0.066, +0.171] | 0.000145 | 27/33 |
| recon | pinn_rothermel | mtt_rothermel_SB | upland | 9 | +0.081 [-0.099, +0.240] | 0.426 | 7/9 |
| recon | pinn_rothermel | dataonly | all | 42 | -0.046 [-0.072, -0.022] | 0.00511 | 17/42 |
| recon | pinn_rothermel | dataonly | lowland | 33 | -0.062 [-0.091, -0.034] | 0.000267 | 10/33 |
| recon | pinn_rothermel | dataonly | upland | 9 | +0.014 [+0.004, +0.027] | 0.0391 | 7/9 |

## RQ2: CFD terrain wind minus uniform ERA5 wind (burned Sørensen)

| Task | Model | Zone | n | Diff [95 % CI] | Wilcoxon p | CFD wins |
|---|---|---|---|---|---|---|
| forecast | mtt_rothermel_SB | all | 39 | +0.010 [+0.006, +0.015] | 4.79e-05 | 33/39 |
| forecast | mtt_rothermel_SB | lowland | 30 | +0.008 [+0.003, +0.013] | 0.00155 | 24/30 |
| forecast | mtt_rothermel_SB | upland | 9 | +0.018 [+0.008, +0.029] | 0.00391 | 9/9 |
| forecast | mtt_rothermel_pinn_pooled_LOO | all | 39 | +0.011 [+0.005, +0.017] | 1.45e-05 | 31/39 |
| forecast | mtt_rothermel_pinn_pooled_LOO | lowland | 30 | +0.009 [+0.003, +0.016] | 0.000591 | 22/30 |
| forecast | mtt_rothermel_pinn_pooled_LOO | upland | 9 | +0.016 [+0.005, +0.030] | 0.00391 | 9/9 |
| recon | pinn_rothermel | all | 42 | +0.002 [-0.009, +0.013] | 0.862 | 19/42 |
| recon | pinn_rothermel | lowland | 33 | +0.003 [-0.011, +0.017] | 0.698 | 16/33 |
| recon | pinn_rothermel | upland | 9 | -0.001 [-0.004, +0.002] | 0.652 | 3/9 |

## RQ3: UK rate-of-spread adjustment factors (× Scott & Burgan model; 95 % bootstrap CI)

| Fuel | S&B model | Factor | 95 % CI | Burned ha |
|---|---|---|---|---|
| semi-natural grassland | GR2 | 0.54 | [0.42, 0.83] | 5252 |
| improved grassland | GR1 | 1.14 | [0.90, 1.48] | 889 |
| heather (dwarf shrub heath) | SH2 | 1.15 | [0.49, 2.83] | 3308 |
| bog | GS2 | 0.43 | [0.29, 0.67] | 2259 |
| bracken | GR4 | 0.39 | [0.28, 0.55] | 96 |
| fen/marsh/swamp | GR4 | 0.53 | [0.48, 0.58] | 1025 |
| scrub | SH5 | 0.46 | [0.36, 0.76] | 87 |
| broadleaf/mixed wood | TL6 | 1.00 | [0.68, 1.39] | 1087 |
| conifer wood | TL3 | 2.68 | [0.92, 4.33] | 269 |
| arable | GR2 | 0.60 | [0.51, 0.72] | 6683 |
| wind multiplier c_w | nan | 0.46 | [0.37, 0.63] |  |
| slope multiplier c_s | nan | 0.85 | [0.67, 1.00] |  |
