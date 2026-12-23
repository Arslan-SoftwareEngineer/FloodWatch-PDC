#!/usr/bin/env python3
"""plot_bench.py bench.csv -- speed-up / throughput bar chart from scripts/bench.sh output."""
import sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = list(csv.DictReader(open(sys.argv[1])))
labels = [r["label"] for r in rows]
wall = [float(r["wall_s"]) for r in rows]
mc = [float(r["mcells_per_s"]) for r in rows]
base = wall[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(labels, [base / w for w in wall], color="#2b6cb0")
ax[0].set_ylabel("speed-up vs first row"); ax[0].set_title("Speed-up"); ax[0].tick_params(axis="x", rotation=30)
ax[1].bar(labels, mc, color="#2f855a")
ax[1].set_ylabel("million cell-updates / s"); ax[1].set_title("Throughput"); ax[1].tick_params(axis="x", rotation=30)
for a in ax:
    a.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("bench.png", dpi=150)
print("wrote bench.png")
