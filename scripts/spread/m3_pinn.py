"""M3 (MANUSCRIPT_PLAN section 6): physics-informed neural network for one fire event (inverse problem).

Unknown      arrival time T(x, y) [h since first VIIRS detection], an MLP with Fourier features.
Physics      anisotropic eikonal  |grad T| * R(x, n, t=T) = 1,  n = grad T / |grad T|  (front normal = spread direction)
             R = r_fuel * exp(-k (m - 10)) * exp(a_w * W.n + a_s * grad z.n)     [km/h]
               W   : CFD 10 m wind (p5 basis x hourly ERA5-Land u10, v10)       m   : Simard EMC of fine dead fuel (%)
               grad z.n : terrain rise along the spread direction (tan of the slope in that direction)
             Residual weighted by sigmoid((t_end - T)/2 h): no physics where the fire never arrived (suppression, rain).
Learned      log r_fuel (6 burnable classes), a_w, a_s, k  with weakly informative priors:
             r ~ logN(ln 0.05 km/h, 1); a_w ~ N(0.25, 0.1) per m/s; a_s ~ N(3.9, 1) (ROS doubles per 10 deg, McArthur);
             k ~ N(0.108, 0.05) per % (Cheney et al. 1998 grass moisture function).
Observations VIIRS detection k at time t_k: min T over its scan x track footprint <= t_k             (fire arrived)
             new detection (first time this ground is seen burning): min T over footprint > t_prev   (not there at previous pass)
             first overpass: min T >= -6 h (ignition shortly before first detection)
             perimeter (EFFIS/EMS): T <= t_end inside (60 m eroded), T > t_end outside (60 m dilated)
             no perimeter: cells > 750 m from every detection are unburned (weak)
Validation   every 4th overpass (after the first) is held out; metrics on held-out detections:
             bracket violation (h) and front position error (km); final-perimeter Sorensen if a perimeter exists.
Usage        python m3_pinn.py <event_id> [--no-physics] [--iters N] [--seed S]
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, rasterio
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from shapely import contains_xy
from spread_common import Event, SM, FUEL_NAMES, NFUEL, RUN_DIR, SCHEME, evaluate, split, footprint_raster

torch.set_num_threads(6)
OUT = RUN_DIR


class Net(nn.Module):
    def __init__(self, hx, hy, t_scale, n_ff=32, sigma=3.0, width=64, depth=4, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(2, n_ff, generator=g) * sigma)
        self.h = torch.tensor([hx, hy]); self.t_scale = t_scale
        layers, d = [], 2 + 2 * n_ff
        for _ in range(depth): layers += [nn.Linear(d, width), nn.SiLU()]; d = width
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, xy):
        z = xy / self.h
        f = z @ self.B
        return self.mlp(torch.cat([z, torch.sin(f), torch.cos(f)], 1)).squeeze(1) * self.t_scale


class Physics(nn.Module):
    """form 'rothermel' (final): R = adj_fuel * R0_roth(m) * (1 + c_w*phi_w(U.n) + c_s*phi_s(tan.n))   [Scott & Burgan model per
    UK class, spread_common.FUEL_SCHEMES]; learned: log adj_fuel ~ N(0, 1), log c_w ~ N(0, 0.5), log c_s ~ N(0, 0.5).
    form 'loglinear' (development runs only): R = r_fuel exp(-k(m-10) + a_w W.n + a_s grad z.n)."""
    def __init__(self, ev, form="rothermel"):
        super().__init__()
        self.form = form
        if form == "rothermel":
            from m4_mtt_baseline import rothermel_tables
            mg, tab = rothermel_tables(int(ev.t0.month))
            R0 = np.zeros((NFUEL, len(mg))); K = np.ones((6, NFUEL))                    # C, B, E, ratio, beta, waf
            for k, (R0t, C, B, E, ratio, beta, waf) in tab.items():
                R0[k] = R0t; K[:, k] = [C, B, E, ratio, beta, waf]
            self.mg0, self.dmg = float(mg[0]), float(mg[1] - mg[0]); self.nmg = len(mg)
            self.R0 = torch.tensor(R0, dtype=torch.float32); self.K = torch.tensor(K, dtype=torch.float32)
            self.log_adj = nn.Parameter(torch.zeros(NFUEL)); self.log_c = nn.Parameter(torch.zeros(2))
        L = ev.layers
        self.grid = torch.tensor(np.stack([L["dzdx"], L["dzdy"], L["Se_u"], L["Se_v"], L["Sn_u"], L["Sn_v"]]), dtype=torch.float32)[None]
        self.fuel = torch.tensor(L["fuel"], dtype=torch.float32)[None, None]
        self.hx, self.hy = ev.hx, ev.hy
        f = ev.forcing; self.th, self.u, self.v, self.m = f.t_h.values, f.u10.values, f.v10.values, f.m.values
        if form == "loglinear":
            self.log_r = nn.Parameter(torch.full((NFUEL,), float(np.log(0.05))))
            self.raw = nn.Parameter(torch.tensor([0.25, 3.9, 0.108]))                 # a_w, a_s, k

    def sample(self, xy):
        g = torch.stack([xy[:, 0] / self.hx, -xy[:, 1] / self.hy], 1)[None, None]      # row 0 = north
        s = torch.nn.functional.grid_sample(self.grid, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]
        fu = torch.nn.functional.grid_sample(self.fuel, g, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0].long()
        return s, fu

    def ros(self, xy, n, t):
        s, fu = self.sample(xy)
        tn = t.detach().numpy()
        ue = torch.tensor(np.interp(tn, self.th, self.u), dtype=torch.float32)
        vn = torch.tensor(np.interp(tn, self.th, self.v), dtype=torch.float32)
        m = torch.tensor(np.interp(tn, self.th, self.m), dtype=torch.float32)
        Wx, Wy = ue * s[2] + vn * s[4], ue * s[3] + vn * s[5]
        if self.form == "rothermel":
            wn = Wx * n[:, 0] + Wy * n[:, 1]; tn_ = s[0] * n[:, 0] + s[1] * n[:, 1]
            fi = ((m - self.mg0) / self.dmg).clamp(0, self.nmg - 1.001); lo = fi.floor().long(); w = fi - lo
            R0 = self.R0[fu, lo] * (1 - w) + self.R0[fu, lo + 1] * w
            C, B, E, ratio, beta, waf = (self.K[i, fu] for i in range(6))
            U = torch.relu(wn) * 0.87 * waf * 196.85 + 1e-3                            # midflame wind along n, ft/min
            phi_w = C * U ** B * ratio ** (-E); phi_s = 5.275 * beta ** (-0.3) * torch.relu(tn_) ** 2
            R = torch.exp(self.log_adj[fu]) * R0 * (1 + torch.exp(self.log_c[0]) * phi_w + torch.exp(self.log_c[1]) * phi_s) * 0.018288
            return torch.where(fu == 0, torch.full_like(R, 1e-3), R.clamp_min(1e-4))
        a_w, a_s, k = self.raw
        log_r = torch.where(fu == 0, torch.tensor(float(np.log(1e-3))), self.log_r[fu])
        return torch.exp(log_r - k * (m - 10) + a_w * (Wx * n[:, 0] + Wy * n[:, 1]) + a_s * (s[0] * n[:, 0] + s[1] * n[:, 1]))

    def prior(self):
        if self.form == "rothermel":
            return (self.log_adj[1:] ** 2).sum() + ((self.log_c / 0.5) ** 2).sum()
        a_w, a_s, k = self.raw
        return (((self.log_r[1:] - np.log(0.05)) / 1.0) ** 2).sum() + ((a_w - 0.25) / 0.1) ** 2 + ((a_s - 3.9) / 1.0) ** 2 + ((k - 0.108) / 0.05) ** 2

    def params(self):
        if self.form == "rothermel":
            c = torch.exp(self.log_c).detach().numpy()
            return {"form": "rothermel", "adj": {FUEL_NAMES[i]: float(np.exp(self.log_adj[i].item())) for i in range(1, NFUEL)},
                    "c_w": float(c[0]), "c_s": float(c[1])}
        a_w, a_s, k = self.raw.detach().numpy()
        return {"r_kmh": {FUEL_NAMES[i]: float(np.exp(self.log_r[i].item())) for i in range(1, NFUEL)},
                "a_w_per_ms": float(a_w), "a_s": float(a_s), "k_per_pct": float(k)}


def footprint_points(d):
    o = np.array([-1 / 3, 0, 1 / 3])
    ox, oy = np.meshgrid(o, o)
    X = d.xk.values[:, None] + ox.ravel()[None] * d.scan.values[:, None]
    Y = d.yk.values[:, None] + oy.ravel()[None] * d.track.values[:, None]
    return torch.tensor(np.stack([X, Y], -1), dtype=torch.float32)                    # (n, 9, 2)


def mmean(x):
    return x.mean() if x.numel() else torch.zeros(())


def softmin(T, tau=0.5):
    return -tau * torch.logsumexp(-T / tau, dim=1)


def run(eid, task="recon", physics=True, iters=4000, seed=0, tc=24.0, horizon=48.0, lam_pde=1.0, sig_t=3.0, verbose=True, form="rothermel"):
    """task recon: every 4th overpass held out, perimeter used, physics only inside the observed burned envelope.
    task forecast: only detections up to tc (h) used, no perimeter, physics everywhere up to tc + horizon."""
    torch.manual_seed(seed); np.random.seed(seed)
    ev = Event(eid); tr, te = split(ev, task, tc, horizon)
    t_hor = ev.t_end if task == "recon" else tc + horizon
    net, ph = Net(ev.hx, ev.hy, t_scale=t_hor, seed=seed), Physics(ev, form)
    P_tr = footprint_points(tr)
    tk = torch.tensor(tr.t_h.values, dtype=torch.float32); tp = torch.tensor(np.nan_to_num(tr.t_prev.values, neginf=-1e9), dtype=torch.float32)
    lo_mask = torch.tensor((tr.is_new & np.isfinite(tr.t_prev)).values); ign = torch.tensor(~np.isfinite(tr.t_prev.values))

    GX, GY = ev.grid_km(); gx, gy = GX.ravel(), GY.ravel(); Xm, Ym = gx * 1000 + ev.cx, gy * 1000 + ev.cy
    FPtr = footprint_raster(ev, tr) < np.inf
    dfp = distance_transform_edt(~FPtr).ravel() * 30
    pin = np.zeros((0, 2)); w_out = 0.1
    if task == "recon" and ev.perimeter is not None:
        inside = contains_xy(ev.perimeter.buffer(-60), Xm, Ym); outside = ~contains_xy(ev.perimeter.buffer(60), Xm, Ym)
        env = contains_xy(ev.perimeter.buffer(300), Xm, Ym); w_out, t_out = 1.0, ev.t_end
        pin = np.c_[gx[inside], gy[inside]]
    else:
        outside = dfp > 750; t_out = ev.t_end if task == "recon" else tc
        env = dfp <= 500 if task == "recon" else np.ones_like(gx, bool)
    pout, penv = np.c_[gx[outside], gy[outside]], np.c_[gx[env], gy[env]]

    params = list(net.parameters()) + (list(ph.parameters()) if physics else [])
    opt = torch.optim.Adam(params, lr=1e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        smin = softmin(net(P_tr.reshape(-1, 2)).reshape(-1, 9))
        L_obs = mmean(torch.relu(smin - tk) ** 2) + mmean(torch.relu(tp - smin)[lo_mask] ** 2) + mmean(torch.relu(-6.0 - smin)[ign] ** 2)
        L_per = torch.zeros(())
        if len(pin):
            L_per = L_per + (torch.relu(net(torch.tensor(pin[np.random.randint(len(pin), size=512)], dtype=torch.float32)) - ev.t_end) ** 2).mean()
        if len(pout):
            L_per = L_per + w_out * (torch.relu(t_out - net(torch.tensor(pout[np.random.randint(len(pout), size=512)], dtype=torch.float32))) ** 2).mean()
        L = (10 * L_obs + L_per) / sig_t ** 2
        if physics:
            xy = torch.tensor(penv[np.random.randint(len(penv), size=4096)], dtype=torch.float32) + (torch.rand(4096, 2) - 0.5) * 0.03
            xy.requires_grad_(True)
            T = net(xy); g = torch.autograd.grad(T.sum(), xy, create_graph=True)[0]
            gn = g.norm(dim=1) + 1e-6
            res = gn * ph.ros(xy, g / gn[:, None], T) - 1
            w = torch.sigmoid((t_hor - T.detach()) / 2.0)
            L_pde = (w * res ** 2).mean()
            L = L + lam_pde * L_pde + 1e-3 * ph.prior()
        L.backward(); opt.step(); sched.step()
        if verbose and (it % 1000 == 0 or it == iters - 1):
            print(f"  it {it:5d} loss {float(L):.4f} obs {float(L_obs):.2f} h^2" + (f" pde {float(L_pde):.4f}" if physics else ""), flush=True)

    with torch.no_grad():
        Tg = net(torch.tensor(np.c_[gx, gy], dtype=torch.float32)).numpy().reshape(GX.shape)
    tag = ("pinn" if form == "loglinear" else "pinn_rothermel") if physics else "dataonly"
    m = {"event_id": eid, "model": tag, "seed": seed, "iters": iters, "n_train_det": len(tr), **evaluate(ev, Tg, te, task),
         "fit_seconds": round(time.time() - t0), "perimeter_seen": bool(task == "recon" and ev.perimeter is not None), "fuel_scheme": SCHEME}
    if physics: m["params"] = json.dumps(ph.params())
    prof = dict(driver="GTiff", height=Tg.shape[0], width=Tg.shape[1], count=1, dtype="float32", crs="EPSG:27700", transform=ev.tr, compress="deflate")
    with rasterio.open(os.path.join(OUT, f"event_{eid}_{task}_{tag}_s{seed}_arrival_h.tif"), "w", **prof) as o: o.write(Tg.astype(np.float32), 1)
    f = os.path.join(OUT, "metrics.jsonl")
    open(f, "a").write(json.dumps(m) + chr(10))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("eid", type=int); ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--task", default="recon", choices=["recon", "forecast"]); ap.add_argument("--tc", type=float, default=24.0)
    ap.add_argument("--iters", type=int, default=4000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--form", default="rothermel", choices=["rothermel", "loglinear"])
    a = ap.parse_args()
    print(json.dumps(run(a.eid, task=a.task, physics=not a.no_physics, iters=a.iters, seed=a.seed, tc=a.tc, form=a.form), indent=1))
