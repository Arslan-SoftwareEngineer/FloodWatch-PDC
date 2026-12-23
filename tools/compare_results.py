#!/usr/bin/env python3
"""compare_results.py A.bin B.bin [tol_m] -- difference between two result grids (CPU vs GPU, 1 vs 4 ranks ...)."""
import sys
import numpy as np

def rd(p):
    with open(p, "rb") as f:
        nx, ny = np.fromfile(f, np.int32, 2); np.fromfile(f, np.float32, 2)
        return np.fromfile(f, np.float32).reshape(ny, nx)

a, b = rd(sys.argv[1]), rd(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
d = np.abs(a - b)
print(f"max |A-B| = {d.max():.3e}   mean |A-B| = {d.mean():.3e}   max A = {a.max():.3f}")
print(f"cells differing by > {tol} m: {(d > tol).sum()} of {d.size}")
print(f"MATCH (within {tol} m)" if d.max() < tol else "DIFFERENT - investigate")
sys.exit(0 if d.max() < tol else 1)
