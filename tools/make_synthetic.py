#!/usr/bin/env python3
"""make_synthetic.py -- create a complete, self-contained FloodWatch test case.
   python3 tools/make_synthetic.py --name synthetic --nx 1024 --ny 1024 --dx 30
   python3 tools/make_synthetic.py --name lake --mode lake --nx 256 --ny 256 --dx 10
   python3 tools/make_synthetic.py --name dam  --mode dam  --nx 512 --ny 128 --dx 5
Writes data/<name>/{dem.bin, rain.csv, villages.csv, hydrograph.csv} and configs/<name>.cfg
Coordinates: origin = north-west corner of the grid, x -> east, y -> south (row index grows with y).
"""
import argparse, os
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="synthetic")
ap.add_argument("--mode", choices=["valley", "lake", "dam"], default="valley")
ap.add_argument("--nx", type=int, default=1024)
ap.add_argument("--ny", type=int, default=1024)
ap.add_argument("--dx", type=float, default=30.0)
ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
nx, ny, dx = a.nx, a.ny, a.dx
Lx, Ly = nx * dx, ny * dx
xs = (np.arange(nx) + 0.5) * dx
ys = (np.arange(ny) + 0.5) * dx
X, Y = np.meshgrid(xs, ys)           # shape (ny, nx), row 0 = north

def smooth_noise(amp, corr_m):
    """Random terrain roughness: white noise low-pass filtered with a Gaussian in Fourier space."""
    n = rng.standard_normal((ny, nx))
    fx = np.fft.fftfreq(nx, d=dx)[None, :]
    fy = np.fft.fftfreq(ny, d=dx)[:, None]
    filt = np.exp(-(2 * np.pi * corr_m) ** 2 * (fx ** 2 + fy ** 2) / 2)
    f = np.real(np.fft.ifft2(np.fft.fft2(n) * filt))
    return amp * f / f.std()

def write_grid(path, arr):
    with open(path, "wb") as f:
        np.array([arr.shape[1], arr.shape[0]], dtype=np.int32).tofile(f)
        np.array([dx, 0.0], dtype=np.float32).tofile(f)
        arr.astype(np.float32).tofile(f)

d = f"data/{a.name}"
os.makedirs(d, exist_ok=True)
os.makedirs("configs", exist_ok=True)
cfg = {"dem": f"{d}/dem.bin", "out": f"results/{a.name}", "sim_hours": a.hours,
       "snap_minutes": 60, "cfl": 0.4, "manning": 0.035, "dt_max": 5.0}
if a.mode == "valley":
    amp, lam, xm = 0.12 * Lx, 0.35 * Ly, 0.5 * Lx
    xc = xm + amp * np.sin(2 * np.pi * Y / lam)            # meandering river centre line
    dist = np.abs(X - xc)
    z = 0.0015 * (Ly - Y)                                  # gentle downstream slope
    z += 0.025 * np.maximum(0.0, dist - 0.04 * Lx)         # valley walls beyond the flood plain
    z -= 3.0 * np.exp(-(dist / (2.0 * dx + 25.0)) ** 2)    # river channel
    z += smooth_noise(0.6, 8 * dx)                         # roughness
    z = np.maximum(z, 0)
    write_grid(f"{d}/dem.bin", z)
    # --- hydrograph (m3/s) entering the river at the northern edge
    with open(f"{d}/hydrograph.csv", "w") as f:
        f.write("time_h,Q_m3s\n")
        for t, q in zip([0, 1, 2, 3, 4, 5, 6, 12], [20, 80, 260, 520, 380, 220, 130, 60]):
            f.write(f"{t},{q}\n")
    # inflow patch: 4 rows, a few cells inside the northern edge, centred on the channel
    jin0, jin1 = 8, 12
    yin = (0.5 * (jin0 + jin1)) * dx
    ic = int(round((xm + amp * np.sin(2 * np.pi * yin / lam)) / dx - 0.5))
    cfg.update(hydrograph=f"{d}/hydrograph.csv", inflow_i0=ic - 2, inflow_i1=ic + 3, inflow_j0=jin0, inflow_j1=jin1)
    # --- 8 rain stations, 6 hourly values (mm/h) with a storm peaking around hour 3
    with open(f"{d}/rain.csv", "w") as f:
        f.write("# station,x_m,y_m,mm_per_hour_interval0,interval1,...\n")
        for k in range(8):
            sx, sy = rng.uniform(0, Lx), rng.uniform(0, Ly)
            scale = rng.uniform(0.6, 1.4)
            vals = scale * np.array([5, 15, 35, 50, 25, 8]) * (1.2 - 0.6 * sy / Ly)
            f.write(f"R{k+1},{sx:.0f},{sy:.0f}," + ",".join(f"{v:.1f}" for v in vals) + "\n")
    cfg["rain"] = f"{d}/rain.csv"
    # --- 30 villages near the river
    with open(f"{d}/villages.csv", "w") as f:
        f.write("name,x_m,y_m\n")
        for k in range(30):
            sy = rng.uniform(0.08, 0.97) * Ly
            side = rng.choice([-1, 1])
            off = rng.uniform(0.01, 0.12) * Lx
            sx = xm + amp * np.sin(2 * np.pi * sy / lam) + side * off
            f.write(f"Village_{k+1:02d},{np.clip(sx, 0, Lx-1):.0f},{sy:.0f}\n")
    cfg["villages"] = f"{d}/villages.csv"
elif a.mode == "lake":   # well-balanced test: still lake over bumpy bed, closed domain
    z = 2.0 + 1.5 * np.exp(-(((X - 0.3 * Lx) ** 2 + (Y - 0.5 * Ly) ** 2) / (0.08 * Lx) ** 2)) \
        + 1.0 * np.exp(-(((X - 0.7 * Lx) ** 2 + (Y - 0.4 * Ly) ** 2) / (0.06 * Lx) ** 2)) + smooth_noise(0.15, 5 * dx)
    z = z - z.min()
    write_grid(f"{d}/dem.bin", z)
    cfg.update(bc="wall", init="lake", init_level=float(z.max() * 0.8), sim_hours=0.1, snap_minutes=3)
else:                    # dam-break on a flat bed, closed domain
    write_grid(f"{d}/dem.bin", np.zeros((ny, nx)))
    cfg.update(bc="wall", init="dambreak", dam_hl=2.0, dam_hr=0.5, sim_hours=0.02, snap_minutes=0.6, manning=0.0)
with open(f"configs/{a.name}.cfg", "w") as f:
    f.write(f"# generated by make_synthetic.py ({a.mode}, {nx}x{ny}, dx={dx} m)\n")
    for k, v in cfg.items():
        f.write(f"{k} = {v}\n")
print(f"wrote data/{a.name}/ and configs/{a.name}.cfg (grid {nx}x{ny}, {nx*ny/1e6:.2f} M cells)")
