"""Rothermel (1972) surface rate of spread with Albini (1976) refinements, as implemented in BehavePlus / FARSITE /
FlamMap (equations as written in Andrews 2018, RMRS-GTR-371). Vectorised numpy. Output in km/h.

Used by m4_mtt_baseline.py --physics rothermel as the OPERATIONAL baseline: what a fire-behaviour analyst would run
today with standard US fuel models, because no UK-calibrated fuel models exist.

Fuel-model parameters below are Scott & Burgan (2005, RMRS-GTR-153) standard models.
!! VERIFY every number against GTR-153 Table 7 before submission (typed from the published table, not machine-read).
Loads in short tons/acre, SAV in 1/ft, depth in ft, Mx (dead extinction moisture) in %.
UK class -> fuel model mapping (assumption; sensitivity runs with the alternatives in brackets are required):
  1 grass/herbaceous -> GR2 [GR4 for Molinia]      2 heath/shrub -> SH2 [SH5 for tall Calluna]
  3 bog on peat      -> GS2 [GR1]                  4 broadleaf/mixed -> TL6 [TU1]
  5 conifer          -> TL3 [TU5]                  6 cropland -> GR2
"""
import numpy as np

#            1h    10h   100h  herb  woody  sav1h sav_herb sav_woody depth  Mx  dynamic
FM = {
    "GR1": (0.10, 0.00, 0.00, 0.30, 0.00, 2200, 2000, 9999, 0.4, 15, True),
    "GR2": (0.10, 0.00, 0.00, 1.00, 0.00, 2000, 1800, 9999, 1.0, 15, True),
    "GR4": (0.25, 0.00, 0.00, 1.90, 0.00, 2000, 1800, 9999, 2.0, 15, True),
    "GS2": (0.50, 0.50, 0.00, 0.60, 1.00, 2000, 1800, 1800, 1.5, 15, True),
    "SH2": (1.35, 2.40, 0.75, 0.00, 3.85, 2000, 9999, 1600, 1.0, 15, False),
    "SH5": (3.60, 2.10, 0.00, 0.00, 2.90, 750, 9999, 1600, 6.0, 15, False),
    "TL3": (0.50, 2.20, 2.80, 0.00, 0.00, 2000, 9999, 9999, 0.3, 20, False),
    "TL6": (2.40, 1.20, 1.20, 0.00, 0.00, 2000, 9999, 9999, 0.3, 25, False),
    "TU1": (0.20, 0.90, 1.50, 0.20, 0.90, 2000, 1800, 1600, 0.6, 20, True),
    "TU5": (4.00, 4.00, 3.00, 0.00, 3.00, 1500, 9999, 750, 1.0, 25, False),
}
UK2FM = {1: "GR2", 2: "SH2", 3: "GS2", 4: "TL6", 5: "TL3", 6: "GR2"}
WAF = {1: 0.4, 2: 0.4, 3: 0.4, 4: 0.15, 5: 0.15, 6: 0.4}       # wind adjustment factor: 20-ft wind -> midflame
TPA = 0.0459137                                               # short tons/acre -> lb/ft^2
FTMIN_TO_KMH = 0.3048 * 60 / 1000
MS_TO_FTMIN = 196.85


def no_wind_no_slope(fm, m1, live_herb=100.0, live_woody=90.0):
    """R0 (ft/min) plus the wind/slope coefficients for one fuel model at 1-h dead moisture m1 (%) (array ok).
    10-h = m1 + 1, 100-h = m1 + 2 (BehavePlus convention); live moistures fixed (sensitivity: 60-150 %)."""
    w1, w10, w100, wh, ww, s1, sh, sw, depth, mx, dyn = FM[fm]
    m1 = np.asarray(m1, float) / 100; mx = mx / 100; mh, mw = live_herb / 100, live_woody / 100
    loads = np.array([w1, w10, w100, wh, ww]) * TPA
    sav = np.array([s1, 109.0, 30.0, sh, sw])
    # dynamic models: herbaceous load cures to dead with fraction T = -1.11 Mherb + 1.33
    dead_herb = 0.0
    if dyn and wh > 0:
        T = np.clip(-1.11 * mh + 1.33, 0, 1); dead_herb = T * loads[3]; loads[3] = (1 - T) * loads[3]
    # classes: dead 1h, 10h, 100h, dead-herb | live herb, live woody
    W = np.array([loads[0], loads[1], loads[2], dead_herb, loads[3], loads[4]])
    S = np.array([sav[0], sav[1], sav[2], sav[3], sav[3], sav[4]])
    dead = np.array([True, True, True, True, False, False])
    M = [m1, m1 + 0.01, m1 + 0.02, m1, np.full_like(m1, mh), np.full_like(m1, mw)]
    rho_p, ST, h = 32.0, 0.0555, 8000.0
    a = S * W / rho_p
    Ad, Al = a[dead].sum(), a[~dead].sum()
    fd, fl = Ad / (Ad + Al), Al / (Ad + Al)
    fij = np.where(dead, a / max(Ad, 1e-12), a / max(Al, 1e-12))
    sig_d, sig_l = (fij * S)[dead].sum(), (fij * S)[~dead].sum()
    sigma = fd * sig_d + fl * sig_l
    rho_b = W.sum() / depth; beta = rho_b / rho_p; beta_op = 3.348 * sigma ** -0.8189
    gmax = sigma ** 1.5 / (495 + 0.0594 * sigma ** 1.5); A = 133 * sigma ** -0.7913
    gamma = gmax * (beta / beta_op) ** A * np.exp(A * (1 - beta / beta_op))
    wn = W * (1 - ST)
    wn_d, wn_l = (fij * wn)[dead].sum(), (fij * wn)[~dead].sum()
    Md = sum(fij[i] * M[i] for i in range(6) if dead[i])
    # live extinction moisture
    ed = np.exp(-138 / S); el = np.exp(-500 / S)
    Wp = (W[dead] * ed[dead]).sum() / max((W[~dead] * el[~dead]).sum(), 1e-12)
    Mfd = sum(W[i] * ed[i] * M[i] for i in range(6) if dead[i]) / max((W[dead] * ed[dead]).sum(), 1e-12)
    mx_l = np.maximum(2.9 * Wp * (1 - Mfd / mx) - 0.226, mx)
    Ml = sum(fij[i] * M[i] for i in range(6) if not dead[i]) if Al > 0 else np.zeros_like(m1)

    def damp(m, mxx):
        r = np.clip(m / mxx, 0, 1)
        return np.clip(1 - 2.59 * r + 5.11 * r ** 2 - 3.52 * r ** 3, 0, 1)
    eta_s = 0.174 * 0.010 ** -0.19
    IR = gamma * (wn_d * h * damp(Md, mx) * eta_s + (wn_l * h * damp(Ml, mx_l) * eta_s if Al > 0 else 0))
    xi = np.exp((0.792 + 0.681 * sigma ** 0.5) * (beta + 0.1)) / (192 + 0.2595 * sigma)
    eps = np.exp(-138 / S); Qig = [250 + 1116 * M[i] for i in range(6)]
    heat_sink = rho_b * (fd * sum(fij[i] * eps[i] * Qig[i] for i in range(6) if dead[i]) +
                         (fl * sum(fij[i] * eps[i] * Qig[i] for i in range(6) if not dead[i]) if Al > 0 else 0))
    R0 = IR * xi / heat_sink
    C = 7.47 * np.exp(-0.133 * sigma ** 0.55); B = 0.02526 * sigma ** 0.54; E = 0.715 * np.exp(-3.59e-4 * sigma)
    return R0, {"C": C, "B": B, "E": E, "ratio": beta / beta_op, "beta": beta}


def directional_ros_kmh(uk_class, m1, wind10_along_ms, tan_along):
    """Rate of spread (km/h) in a given direction for UK fuel class arrays.
    wind10_along_ms: 10 m wind component along the spread direction; tan_along: terrain rise along it.
    Head-fire factors apply to the positive components only (backing fire spreads at R0), as in MTT implementations."""
    uk_class = np.asarray(uk_class); out = np.zeros(np.broadcast(uk_class, m1, wind10_along_ms, tan_along).shape)
    m1 = np.broadcast_to(m1, out.shape); w = np.broadcast_to(wind10_along_ms, out.shape); t = np.broadcast_to(tan_along, out.shape)
    for k, fm in UK2FM.items():
        sel = np.broadcast_to(uk_class == k, out.shape)
        if not sel.any(): continue
        R0, c = no_wind_no_slope(fm, m1[sel])
        U = np.maximum(w[sel], 0) * 0.87 * WAF[k] * MS_TO_FTMIN          # 10 m -> 20 ft (log law ~0.87) -> midflame, ft/min
        phi_w = c["C"] * U ** c["B"] * c["ratio"] ** -c["E"]
        phi_s = 5.275 * c["beta"] ** -0.3 * np.maximum(t[sel], 0) ** 2
        out[sel] = R0 * (1 + phi_w + phi_s) * FTMIN_TO_KMH
    return out


if __name__ == "__main__":
    # sanity check against published magnitudes: GR2 at 6 % 1-h moisture, 5 mi/h midflame, flat -> roughly 20-30 ch/h
    for fm in ("GR2", "SH2", "GS2", "TL6", "TL3"):
        R0, c = no_wind_no_slope(fm, np.array([6.0]))
        U = 5 * 88.0                                                      # 5 mi/h = 440 ft/min midflame
        phi_w = c["C"] * U ** c["B"] * c["ratio"] ** -c["E"]
        R = R0 * (1 + phi_w)
        print(f"{fm}: R0 {R0[0]:.2f} ft/min | 5 mi/h midflame: {R[0]:.1f} ft/min = {R[0] * 0.909:.1f} ch/h = {R[0] * FTMIN_TO_KMH:.2f} km/h")
