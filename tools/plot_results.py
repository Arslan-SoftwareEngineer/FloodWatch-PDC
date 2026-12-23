#!/usr/bin/env python3
"""plot_results.py <run_dir> <dem.bin> [--gif]
Creates in <run_dir>: flood_map.png arrival_time.png snapshots.png [depth.gif]
"""
import sys, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap

def rd(p):
    with open(p, "rb") as f:
        nx, ny = np.fromfile(f, np.int32, 2)
        dx, _ = np.fromfile(f, np.float32, 2)
        return np.fromfile(f, np.float32).reshape(ny, nx), float(dx)

run, demp = sys.argv[1], sys.argv[2]
dem, dx = rd(demp)
hmax, _ = rd(f"{run}/hmax.bin")
arr, _ = rd(f"{run}/arrival.bin")
ny, nx = dem.shape
ext = [0, nx * dx / 1000, ny * dx / 1000, 0]     # km, north up
hill = LightSource(azdeg=315, altdeg=40).hillshade(dem, vert_exag=2, dx=dx, dy=dx)
vill = None
vp = f"{run}/villages_risk.csv"
if os.path.exists(vp):
    import csv
    vill = list(csv.DictReader(open(vp)))
col = {"NONE": "#2ca02c", "LOW": "#f2c500", "MEDIUM": "#ff7f0e", "HIGH": "#d62728", "OUTSIDE": "#999999"}

def draw_villages(ax):
    if not vill:
        return
    for r in vill:
        ax.scatter(float(r["x_m"]) / 1000, float(r["y_m"]) / 1000, s=28, c=col[r["risk"]],
                   edgecolors="k", linewidths=0.6, zorder=5)
    for k, c in col.items():
        if k != "OUTSIDE":
            ax.scatter([], [], c=c, edgecolors="k", label=f"village: {k}")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)

# ---- 1. maximum flood depth + villages
fig, ax = plt.subplots(figsize=(8, 7))
ax.imshow(hill, cmap="gray", extent=ext, alpha=0.9)
m = np.ma.masked_less(hmax, 0.05)
im = ax.imshow(m, cmap="Blues", extent=ext, vmin=0, vmax=max(2.0, float(np.percentile(hmax[hmax > 0.05], 99)) if (hmax > 0.05).any() else 2.0))
plt.colorbar(im, ax=ax, label="maximum water depth [m]", shrink=0.8)
draw_villages(ax)
ax.set_xlabel("x [km]"); ax.set_ylabel("y [km]"); ax.set_title("FloodWatch - maximum flood depth over the forecast")
fig.tight_layout(); fig.savefig(f"{run}/flood_map.png", dpi=150); plt.close(fig)
# ---- 2. arrival time
fig, ax = plt.subplots(figsize=(8, 7))
ax.imshow(hill, cmap="gray", extent=ext, alpha=0.9)
a = np.ma.masked_less(arr, 0) / 60.0
im = ax.imshow(a, cmap="viridis_r", extent=ext)
plt.colorbar(im, ax=ax, label="time until depth >= 10 cm [min]", shrink=0.8)
draw_villages(ax)
ax.set_xlabel("x [km]"); ax.set_ylabel("y [km]"); ax.set_title("Flood arrival time (early-warning lead time)")
fig.tight_layout(); fig.savefig(f"{run}/arrival_time.png", dpi=150); plt.close(fig)
# ---- 3. snapshots
files = sorted(glob.glob(f"{run}/depth_*.bin"))
sel = files if len(files) <= 8 else [files[i] for i in np.linspace(0, len(files) - 1, 8).astype(int)]
cols = min(4, len(sel)); rws = (len(sel) + cols - 1) // cols
fig, axs = plt.subplots(rws, cols, figsize=(4 * cols, 4 * rws), squeeze=False)
vmax = max(1.0, max(float(rd(f)[0].max()) for f in sel))
for ax in axs.ravel():
    ax.axis("off")
for ax, f in zip(axs.ravel(), sel):
    d, _ = rd(f)
    ax.imshow(hill, cmap="gray", extent=ext)
    ax.imshow(np.ma.masked_less(d, 0.05), cmap="Blues", extent=ext, vmin=0, vmax=min(vmax, 4))
    ax.set_title(os.path.basename(f)[6:9] + " (snapshot)", fontsize=9)
fig.suptitle("Water depth snapshots (blue = flooded, saturates at 4 m)")
fig.tight_layout(); fig.savefig(f"{run}/snapshots.png", dpi=120); plt.close(fig)
# ---- 4. optional animation
if "--gif" in sys.argv:
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(hill, cmap="gray", extent=ext)
    im = ax.imshow(np.ma.masked_less(rd(files[0])[0], 0.05), cmap="Blues", extent=ext, vmin=0, vmax=3)
    def upd(k):
        im.set_data(np.ma.masked_less(rd(files[k])[0], 0.05)); ax.set_title(f"snapshot {k}"); return [im]
    FuncAnimation(fig, upd, frames=len(files)).save(f"{run}/depth.gif", writer=PillowWriter(fps=2))
print("wrote plots into", run)
