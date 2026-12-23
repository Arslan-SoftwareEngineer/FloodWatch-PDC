#!/usr/bin/env python3
"""check_tests.py lake.log dam.log -- automatic PASS/FAIL for the two physics tests."""
import re, sys

def snaps(path):
    out = []
    for l in open(path):
        m = re.search(r"max depth\s+([\d.]+) m \| max speed\s+([\d.]+) m/s \| water ([\d.e+]+) m3", l)
        if m:
            out.append(tuple(float(x) for x in m.groups()))
    return out

ok = True

def check(name, cond, detail):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")
    ok &= bool(cond)

lake = snaps(sys.argv[1]); dam = snaps(sys.argv[2])
print("Test 1: lake at rest (well-balanced scheme)")
check("water stays still", max(s[1] for s in lake) < 0.01, f"max speed over run = {max(s[1] for s in lake):.4f} m/s (limit 0.01)")
check("volume conserved", abs(lake[-1][2] / lake[0][2] - 1) < 1e-5, f"relative drift = {abs(lake[-1][2]/lake[0][2]-1):.2e} (limit 1e-5)")
print("Test 2: dam break in a closed basin")
check("mass conserved", abs(dam[-1][2] / dam[0][2] - 1) < 1e-5, f"relative drift = {abs(dam[-1][2]/dam[0][2]-1):.2e} (limit 1e-5)")
check("no new maxima", max(s[0] for s in dam) <= 2.0 + 1e-3, f"max depth = {max(s[0] for s in dam):.4f} m (initial 2.0 m)")
check("wave is moving", dam[-1][1] > 0.5, f"max speed = {dam[-1][1]:.2f} m/s (expected > 0.5)")
print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
sys.exit(0 if ok else 1)
