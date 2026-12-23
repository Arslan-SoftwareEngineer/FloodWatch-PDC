#!/usr/bin/env python3
"""lonlat_to_xy.py <dem.meta.json> in.csv out.csv
Converts a CSV whose first three columns are name, lon, lat (+ any extra columns, e.g. rainfall values)
into FloodWatch coordinates name, x_m, y_m, extras...  (origin = NW corner of the DEM, x east, y south).
Use it for villages.csv and for rain-station files.
"""
import sys, json, csv
from pyproj import Transformer
meta = json.load(open(sys.argv[1]))
tf = Transformer.from_crs("EPSG:4326", f"EPSG:{meta['epsg']}", always_xy=True)
with open(sys.argv[2]) as fi, open(sys.argv[3], "w", newline="") as fo:
    w = csv.writer(fo)
    for row in csv.reader(fi):
        if not row or row[0].startswith("#"):
            continue
        try:
            lon, lat = float(row[1]), float(row[2])
        except ValueError:                      # header line
            w.writerow(["name", "x_m", "y_m"] + row[3:]); continue
        x, y = tf.transform(lon, lat)
        w.writerow([row[0], f"{x - meta['x0_utm']:.1f}", f"{meta['y0_utm'] - y:.1f}"] + row[3:])
print("done ->", sys.argv[3])
