#!/usr/bin/env python3
"""summarize_bench.py -- combine repeated benchmark runs (median) and draw report-ready charts.

    python3 tools/summarize_bench.py

Reads   results/bench_run*.csv   (falls back to bench.csv)
        results/threads_8_16.log (optional: extra OpenMP thread counts, lines "SUMMARY ... threads=N ... wall_s=X")
Writes  results/bench_summary.csv  results/bench_summary.md
        results/bench_summary.png  (log-scale wall time and speed-up)
        results/openmp_scaling.png (speed-up versus thread count, with the ideal line)
"""
import csv, glob, os, re, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PHYSICAL_CORES = 16          # Ryzen 9 8940HX: 16 cores, 32 hardware threads

files = sorted(glob.glob("results/bench_run*.csv")) or ["bench.csv"]
runs = [{r["label"]: r for r in csv.DictReader(open(f))} for f in files]
labels = list(runs[0].keys())

rows = []
for lab in labels:
    walls = [float(r[lab]["wall_s"]) for r in runs if lab in r]
    mcs = [float(r[lab]["mcells_per_s"]) for r in runs if lab in r]
    first = runs[0][lab]
    rows.append(dict(label=lab, gpu="gpu" in first["backend"], ranks=int(first["ranks"]),
                     threads=int(first["threads"]), n=len(walls), wall=statistics.median(walls),
                     wmin=min(walls), wmax=max(walls), mc=statistics.median(mcs)))
serial = rows[0]["wall"]
for r in rows:
    r["speedup"] = serial / r["wall"]
    r["eff"] = None if r["gpu"] else r["speedup"] / (r["ranks"] * r["threads"])

os.makedirs("results", exist_ok=True)
with open("results/bench_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "ranks", "threads", "runs", "median_wall_s", "min_wall_s", "max_wall_s",
                "speedup", "efficiency", "median_mcells_per_s"])
    for r in rows:
        w.writerow([r["label"], r["ranks"], r["threads"], r["n"], f"{r['wall']:.3f}", f"{r['wmin']:.3f}",
                    f"{r['wmax']:.3f}", f"{r['speedup']:.2f}", "" if r["eff"] is None else f"{r['eff']:.3f}",
                    f"{r['mc']:.1f}"])

with open("results/bench_summary.md", "w") as f:
    f.write(f"Median of {len(runs)} run(s). Speed-up is relative to the serial row. Efficiency = speed-up / (ranks x threads).\n\n")
    f.write("| Configuration | Ranks | Threads | Median wall [s] | Range [s] | Speed-up | Efficiency | Mcells/s |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        eff = "n/a" if r["eff"] is None else f"{100 * r['eff']:.0f} %"
        f.write(f"| {r['label']} | {r['ranks']} | {r['threads']} | {r['wall']:.3f} | {r['wmin']:.3f} to {r['wmax']:.3f} "
                f"| {r['speedup']:.1f}x | {eff} | {r['mc']:.0f} |\n")

# ---- chart 1: wall time and speed-up on log axes so the CPU rows stay visible next to the GPU
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
cols = ["#2f855a" if r["gpu"] else "#2b6cb0" for r in rows]
y = range(len(rows))[::-1]
ax[0].barh(list(y), [r["wall"] for r in rows], color=cols)
ax[0].set_xscale("log"); ax[0].set_yticks(list(y)); ax[0].set_yticklabels([r["label"] for r in rows])
ax[0].set_xlabel("wall time for 1 simulated hour [s] (log scale)"); ax[0].set_title("Wall time (lower is better)")
for yy, r in zip(y, rows):
    ax[0].text(r["wall"] * 1.08, yy, f"{r['wall']:.2f} s", va="center", fontsize=8)
ax[0].set_xlim(right=max(r["wall"] for r in rows) * 3)
ax[1].barh(list(y), [r["speedup"] for r in rows], color=cols)
ax[1].set_xscale("log"); ax[1].set_yticks(list(y)); ax[1].set_yticklabels([])
ax[1].set_xlabel("speed-up over serial (log scale)"); ax[1].set_title("Speed-up (blue: CPU, green: GPU)")
for yy, r in zip(y, rows):
    ax[1].text(r["speedup"] * 1.08, yy, f"{r['speedup']:.1f}x", va="center", fontsize=8)
ax[1].set_xlim(right=max(r["speedup"] for r in rows) * 3)
for a in ax:
    a.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig("results/bench_summary.png", dpi=150); plt.close(fig)

# ---- chart 2: OpenMP strong scaling (needs the extra thread counts)
pts = {r["threads"]: r["wall"] for r in rows if r["ranks"] == 1 and not r["gpu"]}
extra = "results/threads_8_16.log"
if os.path.exists(extra):
    for line in open(extra):
        m = re.search(r"threads=(\d+).*wall_s=([\d.]+)", line)
        if m and line.startswith("SUMMARY"):
            pts[int(m.group(1))] = float(m.group(2))
if len(pts) >= 4:
    ts = sorted(pts)
    sp = [serial / pts[t] for t in ts]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(ts, ts, "--", color="#999999", label="ideal (linear)")
    ax.plot(ts, sp, "o-", color="#2b6cb0", label="measured, OpenMP")
    for t, s in zip(ts, sp):
        ax.annotate(f"{s:.1f}x", (t, s), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax.axvline(PHYSICAL_CORES, color="#c05621", lw=1, ls=":")
    ax.text(PHYSICAL_CORES * 1.05, 1.3, f"{PHYSICAL_CORES} physical cores", color="#c05621", fontsize=8, rotation=90)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xticks(ts); ax.set_xticklabels([str(t) for t in ts]); ax.set_yticks([1, 2, 4, 8, 16, 32]); ax.set_yticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("OpenMP threads (1 MPI rank)"); ax.set_ylabel("speed-up over 1 thread")
    ax.set_title("OpenMP strong scaling, 1024 x 1024 grid"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("results/openmp_scaling.png", dpi=150); plt.close(fig)
    print("wrote results/openmp_scaling.png")
print(f"combined {len(runs)} run(s): {', '.join(files)}")
print(open("results/bench_summary.md").read())
