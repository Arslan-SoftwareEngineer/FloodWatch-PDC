#!/usr/bin/env python3
"""prepare_dem.py -- turn an SRTM GeoTIFF into the FloodWatch grid format (metric UTM grid).
   python3 tools/prepare_dem.py --tif srtm.tif --dx 30 --out data/leh/dem.bin [--max-cells 2048]
 * reprojects to the UTM zone of the tile centre (equal-size square cells in metres)
 * fills SRTM voids by nearest-neighbour
 * writes dem.bin and dem.meta.json (EPSG code + UTM coordinates of the NW corner)
"""
import argparse, json
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.crs import CRS
from scipy import ndimage
ap = argparse.ArgumentParser()
ap.add_argument("--tif", required=True)
ap.add_argument("--dx", type=float, default=30.0, help="cell size in metres")
ap.add_argument("--out", required=True)
ap.add_argument("--max-cells", type=int, default=0, help="crop to at most N x N cells from the NW corner")
a = ap.parse_args()
with rasterio.open(a.tif) as src:
    lon = 0.5 * (src.bounds.left + src.bounds.right)
    lat = 0.5 * (src.bounds.bottom + src.bounds.top)
    zone = int((lon + 180) // 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    dst_crs = CRS.from_epsg(epsg)
    tr, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=a.dx)
    dem = np.full((h, w), np.nan, np.float32)
    nodata = src.nodata if src.nodata is not None else -32768
    reproject(rasterio.band(src, 1), dem, src_transform=src.transform, src_crs=src.crs, src_nodata=nodata,
              dst_transform=tr, dst_crs=dst_crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
bad = ~np.isfinite(dem) | (dem < -500)
if bad.any():
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    dem = dem[tuple(idx)]
    print(f"filled {bad.sum()} void cells")
if a.max_cells:
    dem = dem[: a.max_cells, : a.max_cells]
ny, nx = dem.shape
with open(a.out, "wb") as f:
    np.array([nx, ny], np.int32).tofile(f)
    np.array([a.dx, 0.0], np.float32).tofile(f)
    dem.astype(np.float32).tofile(f)
meta = {"epsg": epsg, "x0_utm": tr.c, "y0_utm": tr.f, "dx": a.dx, "nx": nx, "ny": ny,
        "zmin": float(dem.min()), "zmax": float(dem.max())}
json.dump(meta, open(a.out.replace(".bin", ".meta.json"), "w"), indent=2)
print(f"{nx} x {ny} cells ({nx*ny/1e6:.2f} M), elevation {dem.min():.0f}..{dem.max():.0f} m, EPSG:{epsg}")
