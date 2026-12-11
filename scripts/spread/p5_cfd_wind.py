"""M1 (MANUSCRIPT_PLAN section 6): mass-consistent 3-D terrain wind solver (Sherman 1978; the native WindNinja method).

Problem: find u closest to an initial field u0 (log-law profile of the ERA5-Land 10 m wind over the terrain) that is
divergence-free and does not flow through the ground:
    u = u0 + grad(phi),   laplacian(phi) = -div(u0)      (Gauss precision moduli alpha1 = alpha2 = 1, neutral)
    phi = 0 on the lateral and top boundaries (flow-through), d(phi)/dn = 0 on the ground (impermeable).
Discretisation: cell-centred finite volumes on a Cartesian grid, dx = 90 m, dz = 10 m from the lowest ground to
100 m above the highest, then 12 layers stretched by 1.25; terrain as solid (staircase) cells; 7-point two-point flux;
SPD system solved with smoothed-aggregation algebraic multigrid (pyamg) + conjugate gradient, rtol 1e-8.

Linearity: phi depends linearly on u0, and u0 = (ue, vn) x profile(z_agl). So the solution for ANY hourly ERA5 wind is
    U(x, y) = ue * S_east(x, y) + vn * S_north(x, y)
where S_east / S_north are the solutions for a unit westerly / southerly wind. Two solves per event cover every hour.

Output 08_spread_model/wind/event_<id>_wind_basis.tif on the event's 30 m grid (bilinear from 90 m), 10 m above ground:
  1 Se_u  2 Se_v  3 Se_w   (response to a 1 m/s west->east wind: east, north, vertical components)
  4 Sn_u  5 Sn_v  6 Sn_w   (response to a 1 m/s south->north wind)
Diagnostics printed per event: max |div u| after the solve (should be ~0), speed-up range on ridges/valleys.
"""
import os, sys, time
import numpy as np, pandas as pd, rasterio, scipy.sparse as sp, pyamg
from rasterio.warp import reproject, Resampling

R = os.path.join(os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "08_spread_model")
OUT = os.path.join(R, "wind"); os.makedirs(OUT, exist_ok=True)
DX, DZ, CAP, NSTRETCH, STRETCH = 90.0, 10.0, 100.0, 12, 1.25
Z0 = {0: 0.01, 1: 0.03, 2: 0.10, 3: 0.05, 4: 1.0, 5: 1.0, 6: 0.05}   # roughness length (m) per fuel_prelim class
H_AGL = 10.0


def column_grid(dem30, fuel30):
    """Coarsen the 30 m DEM/fuel to 90 m columns and build the vertical layers."""
    ny, nx = (dem30.shape[0] // 3) * 3, (dem30.shape[1] // 3) * 3
    b = lambda a: a[:ny, :nx].reshape(ny // 3, 3, nx // 3, 3)
    zs = np.nanmean(b(dem30), axis=(1, 3)); zs = np.where(np.isnan(zs), np.nanmean(zs), zs)
    f = b(np.nan_to_num(fuel30, nan=1)).reshape(ny // 3, 3, nx // 3, 3).transpose(0, 2, 1, 3).reshape(ny // 3, nx // 3, 9)
    z0 = np.vectorize(lambda k: Z0.get(int(k), 0.05))(np.apply_along_axis(lambda v: np.bincount(v.astype(int), minlength=7).argmax(), 2, f))
    zb = np.floor(zs.min() / DZ) * DZ - DZ                    # one solid layer under the lowest point
    dz = [DZ] * int(np.ceil((zs.max() + CAP - zb) / DZ)) + [DZ * STRETCH ** k for k in range(1, NSTRETCH + 1)]
    zf = zb + np.concatenate([[0], np.cumsum(dz)])            # layer faces
    return zs, z0, np.array(dz), zf


def solve(zs, z0, dz, zf, direction):
    """Unit-wind solve. Returns cell-centre (u, v, w), fluid mask, layer centres, AMG residual history, |div| max."""
    nz, ny, nx = len(dz), *zs.shape
    zc = 0.5 * (zf[:-1] + zf[1:])
    fluid = zc[:, None, None] >= zs[None]                     # staircase terrain: cell centre above ground -> fluid
    idx = -np.ones(fluid.shape, np.int64); idx[fluid] = np.arange(fluid.sum()); n = int(fluid.sum())
    ue, vn = (1.0, 0.0) if direction == "east" else (0.0, 1.0)

    def u0(zagl, z0c, vel):                                   # neutral log law: vel m/s at 10 m AGL, 0 inside the roughness layer
        return vel * np.where(zagl > z0c, np.log(np.maximum(zagl, z0c) / z0c) / np.log(H_AGL / z0c), 0.0)

    # Faces as (P, Q, area, distance, u0 normal); +normal points from P to Q (east, north, up).
    # Boundary faces use Q = -1 (phi = 0 there, distance = half a cell); P = -1 marks a face whose outer side is the boundary.
    F = []
    zx = zc[:, None, None] - 0.5 * (zs[None, :, :-1] + zs[None, :, 1:])
    F.append((idx[:, :, :-1], idx[:, :, 1:], dz[:, None, None] * DX, DX, u0(zx, 0.5 * (z0[:, :-1] + z0[:, 1:])[None], ue)))
    zy = zc[:, None, None] - 0.5 * (zs[None, 1:, :] + zs[None, :-1, :])          # rows north -> south: j+1 is south of j
    F.append((idx[:, 1:, :], idx[:, :-1, :], dz[:, None, None] * DX, DX, u0(zy, 0.5 * (z0[1:, :] + z0[:-1, :])[None], vn)))
    F.append((idx[:-1], idx[1:], DX * DX, (0.5 * (dz[:-1] + dz[1:]))[:, None, None], 0.0))
    B = []                                                    # (cell, sign, area, half distance, u0 normal); sign +1: face on the cell's + side
    B.append((idx[:, :, 0], -1, dz[:, None] * DX, DX / 2, u0(zc[:, None] - zs[None, :, 0], z0[None, :, 0], ue)))     # west
    B.append((idx[:, :, -1], +1, dz[:, None] * DX, DX / 2, u0(zc[:, None] - zs[None, :, -1], z0[None, :, -1], ue)))  # east
    B.append((idx[:, -1, :], -1, dz[:, None] * DX, DX / 2, u0(zc[:, None] - zs[None, -1, :], z0[None, -1, :], vn)))  # south
    B.append((idx[:, 0, :], +1, dz[:, None] * DX, DX / 2, u0(zc[:, None] - zs[None, 0, :], z0[None, 0, :], vn)))     # north
    B.append((idx[-1], +1, DX * DX, dz[-1] / 2, 0.0))                                                                  # top

    # M phi = b, M = -laplacian (SPD); row P: sum_f c_f (phi_P - phi_nb) = net OUTflow of u0 from P
    rows, cols, vals = [], [], []; diag = np.zeros(n); b = np.zeros(n)
    for P, Q, A, d, un in F:
        A = np.broadcast_to(A, P.shape); d = np.broadcast_to(d, P.shape); un = np.broadcast_to(un, P.shape)
        m = (P >= 0) & (Q >= 0); c = (A / d)[m]; p, q, f = P[m], Q[m], (A * un)[m]
        rows += [p, q]; cols += [q, p]; vals += [-c, -c]
        np.add.at(diag, p, c); np.add.at(diag, q, c)
        np.add.at(b, p, f); np.add.at(b, q, -f)               # flow P -> Q is outflow for P, inflow for Q
    for cell, sgn, A, d, un in B:
        A = np.broadcast_to(A, cell.shape); un = np.broadcast_to(un, cell.shape); m = cell >= 0
        np.add.at(diag, cell[m], (A / d)[m]); np.add.at(b, cell[m], sgn * (A * un)[m])
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    res = []
    phi = pyamg.smoothed_aggregation_solver(M, symmetry="symmetric", max_coarse=500).solve(b, tol=1e-8, accel="cg", maxiter=300, residuals=res)

    # corrected face velocities u_f = u0_f + dphi/dn ; cell centre = mean of its two faces on each axis; divergence check
    U = [np.zeros(fluid.shape) for _ in range(3)]; net = np.zeros(n)
    for ax, (P, Q, A, d, un) in enumerate(F):
        A = np.broadcast_to(A, P.shape); d = np.broadcast_to(d, P.shape); un = np.broadcast_to(un, P.shape)
        m = (P >= 0) & (Q >= 0)
        uf = np.where(m, un + (phi[np.where(m, Q, 0)] - phi[np.where(m, P, 0)]) / d, 0.0)   # walls (fluid|solid) carry no flow
        np.add.at(net, P[m], (A * uf)[m]); np.add.at(net, Q[m], -(A * uf)[m])
        sl = [slice(None)] * 3
        lo = [slice(None, -1) if k == 2 - ax else slice(None) for k in range(3)]
        hi = [slice(1, None) if k == 2 - ax else slice(None) for k in range(3)]
        if ax == 1: lo, hi = hi, lo                           # y faces were built south(P)=row j+1, north(Q)=row j
        U[ax][tuple(lo)] += 0.5 * uf; U[ax][tuple(hi)] += 0.5 * uf
    for k, (cell, sgn, A, d, un) in enumerate(B):
        A = np.broadcast_to(A, cell.shape); un = np.broadcast_to(un, cell.shape); m = cell >= 0
        ub = np.where(m, un - sgn * phi[np.where(m, cell, 0)] / d, 0.0)   # dphi/dn across the half cell to phi = 0
        np.add.at(net, cell[m], sgn * (A * ub)[m])
        ax = [0, 0, 1, 1, 2][k]
        sel = [(slice(None), slice(None), 0), (slice(None), slice(None), -1), (slice(None), -1, slice(None)),
               (slice(None), 0, slice(None)), (-1, slice(None), slice(None))][k]
        U[ax][sel] += 0.5 * ub
    vol = (dz[:, None, None] * DX * DX * np.ones((1, ny, nx)))[fluid]
    return U, fluid, zc, res, float(np.abs(net / vol).max())


def agl_slice(U, fluid, zc, zs):
    """Interpolate each component to H_AGL above the local ground (between the two fluid cells that bracket it)."""
    zagl = zc[:, None, None] - zs[None]
    out = []
    for a in "xyz":
        f = np.where(fluid, U[a], np.nan)
        k = np.argmax(fluid & (zagl >= H_AGL), axis=0)        # first fluid cell at/above 10 m AGL
        k0 = np.maximum(k - 1, 0)
        jj, ii = np.indices(zs.shape)
        z1, z0_ = zagl[k, jj, ii], zagl[k0, jj, ii]
        f1, f0 = f[k, jj, ii], f[k0, jj, ii]
        w = np.clip((H_AGL - z0_) / np.maximum(z1 - z0_, 1e-6), 0, 1)
        v = np.where(np.isnan(f0) | (k0 == k), f1, f0 + w * (f1 - f0))
        out.append(v)
    return out


def run(eid):
    src = os.path.join(R, "domains", f"event_{eid}.tif"); dst = os.path.join(OUT, f"event_{eid}_wind_basis.tif")
    if os.path.exists(dst): return "skip"
    with rasterio.open(src) as s:
        dem, fuel, prof = s.read(1), s.read(8), s.profile; tr30 = s.transform
    zs, z0, dz, zf = column_grid(dem, fuel)
    t = time.time(); bands = []; diag = []
    for direction in ("east", "north"):
        U, fluid, zc, res, divmax = solve(zs, z0, dz, zf, direction)
        bands += agl_slice(dict(zip("xyz", U)), fluid, zc, zs)
        sp_ = np.hypot(bands[-3], bands[-2])
        diag.append(f"{direction}: cells {int(fluid.sum()):,}, AMG iters {len(res) - 1}, max|div u| {divmax:.1e} 1/s, speed-up {np.nanpercentile(sp_, 2):.2f}-{np.nanpercentile(sp_, 98):.2f}")
    tr90 = rasterio.Affine(DX, 0, tr30.c, 0, -DX, tr30.f)
    outb = np.full((6, dem.shape[0], dem.shape[1]), np.nan, np.float32)
    for i, a in enumerate(bands):
        reproject(a.astype(np.float32), outb[i], src_transform=tr90, src_crs="EPSG:27700", dst_transform=tr30,
                  dst_crs="EPSG:27700", resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    prof.update(count=6, dtype="float32", nodata=np.nan)
    with rasterio.open(dst, "w", **prof) as d:
        d.write(outb)
        for i, nme in enumerate(["Se_u", "Se_v", "Se_w", "Sn_u", "Sn_v", "Sn_w"], 1): d.set_band_description(i, nme)
    return f"{time.time() - t:.0f} s | " + " | ".join(diag)


if __name__ == "__main__":
    ev = pd.read_csv(os.path.join(R, "events", "events_spread.csv"))
    ids = [int(a) for a in sys.argv[1:]] or ev.sort_values("tier").event_id.tolist()
    for eid in ids:
        print(eid, run(eid), flush=True)
