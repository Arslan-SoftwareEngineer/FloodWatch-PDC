#!/usr/bin/env python3
"""FloodWatch GUI server.

Runs the real solver (floodwatch_cpu / floodwatch_gpu) from a browser and shows what comes out.
Needs only the Python standard library plus numpy and Pillow.

    python3 gui/server.py              then open http://127.0.0.1:8765
    python3 gui/server.py --open       also opens the browser
    python3 gui/server.py --port 9000
"""
import argparse, csv, glob, io, json, os, re, shutil, signal, statistics, subprocess, threading, time, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)           # the floodwatch folder (src/, configs/, results/ ...)
os.chdir(ROOT)

JOBS = {}                              # run id -> job dict (this server session)
LOCK = threading.Lock()
ACTIVE = {"kind": None, "id": None}    # one solver run (or lab experiment) at a time
LAB = {"state": "idle", "items": [], "current": None, "proc": None, "cancel": False, "meta": {}}
HILL_CACHE = {}
STATIC = {"/static/app.js": "application/javascript", "/static/style.css": "text/css"}
RISKS = ("NONE", "LOW", "MEDIUM", "HIGH")


# ----------------------------------------------------------------------------- helpers
def read_cfg(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def grid_header(path):
    with open(path, "rb") as f:
        nx, ny = np.fromfile(f, np.int32, 2)
        dx = float(np.fromfile(f, np.float32, 2)[0])
    return int(nx), int(ny), dx


def read_grid(path):
    with open(path, "rb") as f:
        nx, ny = np.fromfile(f, np.int32, 2)
        dx, _ = np.fromfile(f, np.float32, 2)
        a = np.fromfile(f, np.float32).reshape(ny, nx)
    return a, float(dx)


def risk_label(d):
    if d < 0.10: return "NONE"
    if d < 0.50: return "LOW"
    if d < 1.50: return "MEDIUM"
    return "HIGH"


def presets():
    out = []
    for p in sorted(glob.glob("configs/*.cfg")):
        name = os.path.basename(p)[:-4]
        c = read_cfg(p)
        need = [c.get(k) for k in ("dem", "rain", "villages")]
        if "rain" not in c or "villages" not in c or not all(f and os.path.exists(f) for f in need):
            continue                    # flood scenarios only, not the lake / dam tests
        nx, ny, dx = grid_header(c["dem"])
        out.append({"name": name, "nx": nx, "ny": ny, "dx": dx, "hours": float(c.get("sim_hours", 6)),
                    "size_km": [nx * dx / 1000, ny * dx / 1000]})
    return out


def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return r.stdout if r.returncode == 0 else ""
    except Exception:
        return ""


def gpu_name():
    o = sh(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).strip().splitlines()
    return o[0] if o else None


def physical_cores():
    o = sh(["lscpu", "-p=core,socket"])
    return len({l for l in o.splitlines() if l and not l.startswith("#")}) or None


def safe_id(s):
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", s or ""))


def run_dir(rid):
    return "results/" + rid[6:] if rid.startswith("saved-") else "results/gui/" + rid


def run_meta(rid):
    if rid.startswith("saved-"):
        name = rid[6:]
        c = read_cfg(f"configs/{name}.cfg")
        return {"preset": name, "hours": float(c.get("sim_hours", 6)), "snap_minutes": float(c.get("snap_minutes", 60)),
                "backend": "saved", "ranks": None, "threads": None, "rain_scale": 1.0, "inflow_scale": 1.0}
    with open(run_dir(rid) + "/meta.json") as f:
        return json.load(f)


def snap_files(out, nx, ny):
    """Snapshot files that are completely written (the solver may still be busy with the next one)."""
    want = 16 + 4 * nx * ny
    return sorted(p for p in glob.glob(out + "/depth_*.bin") if os.path.getsize(p) == want)


def snap_times(meta, n):
    """Minutes of each snapshot: every snap_minutes, plus one at the very end if the end is not on the grid."""
    T, s = meta["hours"] * 60, meta["snap_minutes"]
    t = [min(i * s, T) for i in range(n)]
    if n > 1 and abs(round(T / s) * s - T) > 1e-6 and n == int(T // s) + 2:
        t[-1] = T
    return t


# ----------------------------------------------------------------------------- storm inputs
def read_rain(path):
    st = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split(",")
            st.append({"name": p[0], "x": float(p[1]), "y": float(p[2]), "mmph": [float(v) for v in p[3:]]})
    return st


def read_hydro(path):
    pts = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.lower().startswith("time_h"):
                continue
            a, b = s.split(",")[:2]
            pts.append([float(a), float(b)])
    return pts


def storm_inputs(preset, rain_scale, inflow_scale):
    c = read_cfg(f"configs/{preset}.cfg")
    st = read_rain(c["rain"])
    for s in st:
        s["mmph"] = [v * rain_scale for v in s["mmph"]]
    n = max(len(s["mmph"]) for s in st)
    mean = [statistics.fmean([s["mmph"][k] for s in st if k < len(s["mmph"])]) for k in range(n)]
    hy = [[t, q * inflow_scale] for t, q in read_hydro(c["hydrograph"])] if "hydrograph" in c else []
    return {"stations": st, "rain_mean": mean, "rain_interval_min": float(c.get("rain_interval_min", 60)), "hydro": hy}


def scaled_copy(src, dst, factor, kind):
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.lower().startswith(("time_h", "station")):
                g.write(line); continue
            p = s.split(",")
            p = p[:3] + [f"{float(v) * factor:.4f}" for v in p[3:]] if kind == "rain" else [p[0]] + [f"{float(v) * factor:.4f}" for v in p[1:]]
            g.write(",".join(p) + "\n")


# ----------------------------------------------------------------------------- building a solver command
def build_cmd(p, out, snap):
    preset = p.get("preset")
    if preset not in [x["name"] for x in presets()]:
        raise ValueError("unknown scenario")
    backend = "gpu" if p.get("backend") == "gpu" else "cpu"
    binary = f"floodwatch_{backend}"
    if not os.path.exists(binary):
        raise ValueError(f"{binary} is not built (run make {backend})")
    ranks = max(1, min(int(p.get("ranks", 1)), 16))
    threads = 1 if backend == "gpu" else max(1, min(int(p.get("threads", 1)), 64))
    hours = max(0.25, min(float(p.get("hours", 6)), 24))
    rain = max(0.0, min(float(p.get("rain_scale", 1.0)), 5.0))
    inflow = max(0.0, min(float(p.get("inflow_scale", 1.0)), 5.0))
    cfg = read_cfg(f"configs/{preset}.cfg")
    os.makedirs(out, exist_ok=True)
    scaled_copy(cfg["rain"], out + "/rain.csv", rain, "rain")
    args = [f"configs/{preset}.cfg", f"out={out}", f"sim_hours={hours}", f"snap_minutes={snap}", f"rain={out}/rain.csv"]
    if "hydrograph" in cfg:
        scaled_copy(cfg["hydrograph"], out + "/hydro.csv", inflow, "hydro")
        args.append(f"hydrograph={out}/hydro.csv")
    mpirun = shutil.which("mpirun")
    if not mpirun and ranks > 1:
        raise ValueError("mpirun not found (run: module load mpi/openmpi)")
    cmd = ([mpirun, "--bind-to", "none", "--oversubscribe", "-np", str(ranks)] if mpirun else []) + ["./" + binary] + args
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMPI_MCA_btl_vader_single_copy_mechanism="none")
    meta = {"preset": preset, "backend": backend, "ranks": ranks, "threads": threads, "hours": hours,
            "rain_scale": rain, "inflow_scale": inflow, "snap_minutes": snap}
    return cmd, env, meta


def parse_summary(txt):
    out = {}
    m = re.search(r"^SUMMARY (.*)$", txt, re.M)
    if m:
        out["summary"] = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
    m = re.search(r"^FORECAST: (.*)$", txt, re.M)
    if m:
        out["forecast_line"] = m.group(1)
    return out


# ----------------------------------------------------------------------------- normal runs
def start_job(p):
    hours = max(0.25, min(float(p.get("hours", 6)), 24))
    snap = 15 if hours <= 6 else 30
    rid = time.strftime("%H%M%S") + "-" + uuid.uuid4().hex[:5]
    out = run_dir(rid)
    try:
        cmd, env, meta = build_cmd(p, out, snap)
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    nx, ny, dx = grid_header(read_cfg(f"configs/{meta['preset']}.cfg")["dem"])
    meta["created"] = time.time()
    meta["cmd"] = " ".join(cmd)
    with open(out + "/meta.json", "w") as f:
        json.dump(meta, f)
    job = {"id": rid, "meta": meta, "state": "running", "log": [], "t0": time.time(), "cmd": " ".join(cmd), "nx": nx, "ny": ny,
           "expected_snaps": int(hours * 60 // snap) + 1 + (1 if (hours * 60) % snap else 0)}
    with LOCK:
        if ACTIVE["kind"]:
            shutil.rmtree(out, ignore_errors=True)
            raise RuntimeError("another run is in progress")
        ACTIVE.update(kind="run", id=rid)
        JOBS[rid] = job
    job["proc"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    threading.Thread(target=watch_job, args=(job,), daemon=True).start()
    return rid


def watch_job(job):
    for line in job["proc"].stdout:
        job["log"].append(line.rstrip("\n"))
    rc = job["proc"].wait()
    job["wall"] = time.time() - job["t0"]
    state = "cancelled" if job.get("cancelled") else ("done" if rc == 0 else "failed")
    out = run_dir(job["id"])
    with open(out + "/run.log", "w") as f:
        f.write("\n".join(job["log"]) + "\n")
    if state == "done":
        try:
            with open(out + "/summary.json", "w") as f:
                json.dump(build_result(job["id"]), f)
        except Exception as e:
            job["log"].append(f"(could not store summary: {e})")
    with LOCK:
        if ACTIVE["id"] == job["id"]:
            ACTIVE.update(kind=None, id=None)
    job["state"] = state


def job_status(job, since):
    out = run_dir(job["id"])
    n = len(snap_files(out, job["nx"], job["ny"]))
    prog = 1.0 if job["state"] == "done" else min(0.97, n / max(1, job["expected_snaps"]))
    return {"id": job["id"], "state": job["state"], "progress": prog, "elapsed": time.time() - job["t0"], "snaps": n,
            "log": job["log"][since:], "next": len(job["log"]), "cmd": job["cmd"], "meta": job["meta"]}


# ----------------------------------------------------------------------------- results
def build_result(rid):
    out = run_dir(rid)
    meta = run_meta(rid)
    cfg = read_cfg(f"configs/{meta['preset']}.cfg")
    nx, ny, dx = grid_header(cfg["dem"])
    hm, _ = read_grid(out + "/hmax.bin")
    villages = []
    with open(out + "/villages_risk.csv") as f:
        for r in csv.DictReader(f):
            villages.append({"name": r["village"], "x": float(r["x_m"]), "y": float(r["y_m"]), "depth": float(r["max_depth_m"]),
                             "arrival": None if r["arrival_min"] == "NA" else float(r["arrival_min"]), "risk": r["risk"]})
    res = {"id": rid, "meta": meta, "nx": nx, "ny": ny, "dx": dx, "size_km": [nx * dx / 1000, ny * dx / 1000],
           "villages": villages, "counts": {k: sum(1 for v in villages if v["risk"] == k) for k in RISKS},
           "max_depth": float(hm.max()), "flooded_km2": float((hm >= 0.10).sum() * dx * dx / 1e6),
           "snapshots": len(snap_files(out, nx, ny))}
    job = JOBS.get(rid)
    if job:
        txt = "\n".join(job["log"])
    else:
        txt = open(out + "/run.log").read() if os.path.exists(out + "/run.log") else ""
    res.update(parse_summary(txt))
    res["log"] = txt
    return res


def get_result(rid):
    out = run_dir(rid)
    if os.path.exists(out + "/summary.json"):
        with open(out + "/summary.json") as f:
            res = json.load(f)
        res["snapshots"] = len(snap_files(out, res["nx"], res["ny"]))
        return res
    return build_result(rid)


def list_runs():
    rows = []
    for p in glob.glob("results/gui/*/summary.json"):
        try:
            with open(p) as f:
                r = json.load(f)
        except Exception:
            continue
        s, m = r.get("summary", {}), r["meta"]
        rows.append({"id": r["id"], "created": m.get("created", os.path.getmtime(p)), "preset": m["preset"], "backend": m["backend"],
                     "ranks": m["ranks"], "threads": m["threads"], "hours": m["hours"], "rain_scale": m["rain_scale"],
                     "inflow_scale": m["inflow_scale"], "wall": float(s["wall_s"]) if "wall_s" in s else None,
                     "mcells": float(s["mcells_per_s"]) if "mcells_per_s" in s else None, "max_depth": r["max_depth"],
                     "counts": r["counts"], "nx": r["nx"], "ny": r["ny"]})
    rows.sort(key=lambda r: -r["created"])
    return rows


def hillshade(preset):
    if preset in HILL_CACHE:
        return HILL_CACHE[preset]
    dem, dx = read_grid(read_cfg(f"configs/{preset}.cfg")["dem"])
    gy, gx = np.gradient(dem.astype(np.float64), dx)
    slope = np.arctan(2.0 * np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(40)
    hs = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)
    HILL_CACHE[preset] = (60 + 190 * hs).astype(np.float32)
    return HILL_CACHE[preset]


def ramp(v, stops):
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty(v.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(v, xs, cols[:, c])
    return out


DEPTH_STOPS = [(0.0, (198, 219, 239)), (0.5, (107, 174, 214)), (1.5, (33, 113, 181)), (3.0, (8, 48, 107))]
ARR_STOPS = [(0.0, (253, 231, 37)), (0.25, (94, 201, 98)), (0.5, (33, 145, 140)), (0.75, (59, 82, 139)), (1.0, (68, 1, 84))]


def render(rid, kind):
    meta = run_meta(rid)
    out = run_dir(rid)
    base = np.repeat(hillshade(meta["preset"])[..., None], 3, axis=2)
    if kind == "terrain":
        img = base
    elif kind == "arrival":
        a, _ = read_grid(out + "/arrival.bin")
        col = ramp(np.clip(a / 60.0 / (meta["hours"] * 60), 0, 1), ARR_STOPS)
        img = np.where((a >= 0)[..., None], 0.15 * base + 0.85 * col, base)
    else:
        if kind == "depth":
            h, _ = read_grid(out + "/hmax.bin")
        else:
            h, _ = read_grid(out + f"/depth_{int(kind[4:]):03d}.bin")
        col = ramp(h, DEPTH_STOPS)
        alpha = np.clip(0.55 + 0.4 * np.minimum(h, 1.0), 0, 0.95)[..., None]
        img = np.where((h >= 0.05)[..., None], (1 - alpha) * base + alpha * col, base)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def probe(rid, x, y):
    meta = run_meta(rid)
    out = run_dir(rid)
    cfg = read_cfg(f"configs/{meta['preset']}.cfg")
    nx, ny, dx = grid_header(cfg["dem"])
    ci, cj = min(max(int(x // dx), 0), nx - 1), min(max(int(y // dx), 0), ny - 1)
    files = snap_files(out, nx, ny)
    h = [float(np.memmap(p, dtype=np.float32, mode="r", offset=16, shape=(ny, nx))[cj, ci]) for p in files]
    ground = np.memmap(cfg["dem"], dtype=np.float32, mode="r", offset=16, shape=(ny, nx))[cj, ci]
    hmax = np.memmap(out + "/hmax.bin", dtype=np.float32, mode="r", offset=16, shape=(ny, nx))[cj, ci]
    arr = float(np.memmap(out + "/arrival.bin", dtype=np.float32, mode="r", offset=16, shape=(ny, nx))[cj, ci])
    return {"x": (ci + 0.5) * dx, "y": (cj + 0.5) * dx, "t": snap_times(meta, len(files)), "h": h, "ground": float(ground),
            "hmax": float(hmax), "arrival": None if arr < 0 else arr / 60.0}


def score(rid, points):
    meta = run_meta(rid)
    out = run_dir(rid)
    nx, ny, dx = grid_header(read_cfg(f"configs/{meta['preset']}.cfg")["dem"])
    hm, _ = read_grid(out + "/hmax.bin")
    ar, _ = read_grid(out + "/arrival.bin")
    res = []
    for p in points[:200]:
        x, y = float(p["x"]), float(p["y"])
        if not (0 <= x < nx * dx and 0 <= y < ny * dx):
            res.append({"name": p.get("name", "?"), "x": x, "y": y, "depth": None, "arrival": None, "risk": "OUTSIDE"})
            continue
        ci, cj = int(x // dx), int(y // dx)
        sl = (slice(max(cj - 1, 0), cj + 2), slice(max(ci - 1, 0), ci + 2))     # same 3x3 block as the solver
        d = float(hm[sl].max())
        a = ar[sl]
        a = a[a >= 0]
        res.append({"name": p.get("name", "?"), "x": x, "y": y, "depth": d, "arrival": float(a.min()) / 60.0 if a.size else None,
                    "risk": risk_label(d)})
    return res


def places(preset):
    c = read_cfg(f"configs/{preset}.cfg")
    out = []
    with open(c["villages"]) as f:
        for r in csv.DictReader(f):
            out.append({"name": r["name"], "x": float(r["x_m"]), "y": float(r["y_m"])})
    return out


def render_diff(a, b):
    ma, mb = run_meta(a), run_meta(b)
    if ma["preset"] != mb["preset"]:
        raise ValueError("the two runs use different scenarios")
    ha, _ = read_grid(run_dir(a) + "/hmax.bin")
    hb, _ = read_grid(run_dir(b) + "/hmax.bin")
    d = hb - ha
    base = np.repeat(hillshade(ma["preset"])[..., None], 3, axis=2)
    more = ramp(np.clip(d / 1.5, 0, 1), [(0, (253, 224, 190)), (0.5, (244, 109, 67)), (1, (165, 0, 38))])
    less = ramp(np.clip(-d / 1.5, 0, 1), [(0, (200, 225, 245)), (0.5, (69, 117, 180)), (1, (20, 40, 120))])
    img = np.where((d > 0.05)[..., None], 0.2 * base + 0.8 * more, np.where((d < -0.05)[..., None], 0.2 * base + 0.8 * less, base))
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def bench_table():
    runs = sorted(glob.glob("results/bench_run*.csv")) or (["bench.csv"] if os.path.exists("bench.csv") else [])
    rows, order = {}, []
    for p in runs:
        with open(p) as f:
            for r in csv.DictReader(f):
                k = r["label"]
                if k not in rows:
                    rows[k] = {"ranks": int(r["ranks"]), "threads": int(r["threads"]),
                               "backend": "GPU" if "gpu" in r["backend"] else "CPU", "walls": [], "mc": []}
                    order.append(k)
                rows[k]["walls"].append(float(r["wall_s"]))
                rows[k]["mc"].append(float(r["mcells_per_s"]))
    out = [{"label": k, "ranks": rows[k]["ranks"], "threads": rows[k]["threads"], "backend": rows[k]["backend"],
            "wall": statistics.median(rows[k]["walls"]), "wmin": min(rows[k]["walls"]), "wmax": max(rows[k]["walls"]),
            "mcells": statistics.median(rows[k]["mc"]), "n": len(rows[k]["walls"])} for k in order]
    serial = next((r for r in out if r["label"].lower().startswith("serial")), None)
    for r in out:
        r["speedup"] = serial["wall"] / r["wall"] if serial else None
    return {"rows": out, "runs": len(runs)}


def saved_runs():
    out = []
    for d in sorted(glob.glob("results/*/hmax.bin")):
        name = os.path.basename(os.path.dirname(d))
        if os.path.exists(f"configs/{name}.cfg") and os.path.exists(f"results/{name}/villages_risk.csv"):
            out.append(name)
    return out


# ----------------------------------------------------------------------------- Speed Lab
def lab_start(p):
    hours = max(0.25, min(float(p.get("hours", 1)), 6))
    repeats = max(1, min(int(p.get("repeats", 1)), 3))
    cfgs = p.get("configs") or []
    if not cfgs or len(cfgs) > 12:
        raise ValueError("pick between 1 and 12 setups")
    tag = "lab-" + uuid.uuid4().hex[:6]
    plan = []
    try:
        for i, c in enumerate(cfgs):
            q = {"preset": p.get("preset"), "hours": hours, "backend": c.get("backend"), "ranks": c.get("ranks", 1), "threads": c.get("threads", 1)}
            out = f"results/gui/{tag}/{i}"
            cmd, env, meta = build_cmd(q, out, snap=hours * 60)       # only the first and last snapshot are written
            plan.append({"label": str(c.get("label", f"setup {i + 1}"))[:40], "backend": meta["backend"], "ranks": meta["ranks"],
                         "threads": meta["threads"], "cmd": cmd, "env": env, "walls": [], "mcells": [], "status": "pending"})
    except Exception:
        shutil.rmtree(f"results/gui/{tag}", ignore_errors=True)
        raise
    with LOCK:
        if ACTIVE["kind"]:
            shutil.rmtree(f"results/gui/{tag}", ignore_errors=True)
            raise RuntimeError("another run is in progress")
        ACTIVE.update(kind="lab", id=tag)
        LAB.update(state="running", items=plan, current=None, cancel=False,
                   meta={"preset": p.get("preset"), "hours": hours, "repeats": repeats, "tag": tag})
    threading.Thread(target=lab_worker, args=(tag, repeats), daemon=True).start()
    return tag


def lab_worker(tag, repeats):
    try:
        for it in LAB["items"]:
            for _ in range(repeats):
                if LAB["cancel"]:
                    break
                it["status"] = "running"
                LAB["current"] = it["label"]
                pr = subprocess.Popen(it["cmd"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=it["env"], start_new_session=True)
                LAB["proc"] = pr
                txt = pr.communicate()[0]
                s = parse_summary(txt).get("summary")
                if pr.returncode == 0 and s:
                    it["walls"].append(float(s["wall_s"]))
                    it["mcells"].append(float(s["mcells_per_s"]))
                elif not LAB["cancel"]:
                    it["status"] = "failed"
                    it["error"] = txt.strip().splitlines()[-1][:200] if txt.strip() else "no output"
                    break
            if it["status"] == "running":
                it["status"] = "done" if it["walls"] else "pending"
            if LAB["cancel"]:
                break
    finally:
        LAB["state"] = "cancelled" if LAB["cancel"] else "done"
        LAB["current"] = None
        shutil.rmtree(f"results/gui/{tag}", ignore_errors=True)
        with LOCK:
            ACTIVE.update(kind=None, id=None)


def lab_status():
    items = [{k: v for k, v in it.items() if k not in ("cmd", "env")} for it in LAB["items"]]
    return {"state": LAB["state"], "current": LAB["current"], "meta": LAB["meta"], "items": items}


# ----------------------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    server_version = "FloodWatchGUI"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, open(HERE + "/index.html", "rb").read(), "text/html; charset=utf-8")
            if u.path in STATIC:
                return self.send(200, open(HERE + u.path[7:], "rb").read(), STATIC[u.path] + "; charset=utf-8")
            if u.path == "/api/info":
                return self.send(200, {"presets": presets(), "cpu": os.path.exists("floodwatch_cpu"), "gpu": os.path.exists("floodwatch_gpu"),
                                       "gpu_name": gpu_name(), "threads": os.cpu_count(), "cores": physical_cores(),
                                       "mpirun": bool(shutil.which("mpirun")), "saved": saved_runs(),
                                       "busy": ACTIVE["id"] if ACTIVE["kind"] == "run" else None, "lab_busy": ACTIVE["kind"] == "lab"})
            if u.path == "/api/job":
                job = JOBS.get(q.get("id", ""))
                if not job:
                    return self.send(404, {"error": "no such run"})
                return self.send(200, job_status(job, int(q.get("since", 0))))
            if u.path == "/api/result":
                rid = q.get("id", "")
                if not safe_id(rid) or not os.path.exists(run_dir(rid) + "/hmax.bin"):
                    return self.send(404, {"error": "no results for that run"})
                return self.send(200, get_result(rid))
            if u.path == "/api/runs":
                return self.send(200, list_runs())
            if u.path == "/api/inputs":
                return self.send(200, storm_inputs(q["preset"], float(q.get("rain", 1)), float(q.get("inflow", 1))))
            if u.path == "/api/probe":
                if not safe_id(q.get("id", "")):
                    return self.send(404, {"error": "bad id"})
                return self.send(200, probe(q["id"], float(q["x"]), float(q["y"])))
            if u.path == "/api/bench":
                return self.send(200, bench_table())
            if u.path == "/api/places":
                return self.send(200, places(q["preset"]))
            if u.path == "/api/lab/status":
                return self.send(200, lab_status())
            m = re.fullmatch(r"/img/([A-Za-z0-9_-]+)/(terrain|depth|arrival|snap\d{1,3})\.png", u.path)
            if m:
                if not os.path.isdir(run_dir(m.group(1))):
                    return self.send(404, {"error": "no such run"})
                return self.send(200, render(m.group(1), m.group(2)), "image/png")
            m = re.fullmatch(r"/diff/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)\.png", u.path)
            if m:
                try:
                    return self.send(200, render_diff(m.group(1), m.group(2)), "image/png")
                except ValueError as e:
                    return self.send(400, {"error": str(e)})
            if u.path == "/results/openmp_scaling.png" and os.path.exists("results/openmp_scaling.png"):
                return self.send(200, open("results/openmp_scaling.png", "rb").read(), "image/png")
            return self.send(404, {"error": "not found"})
        except Exception as e:
            return self.send(500, {"error": str(e)})

    def do_POST(self):
        u = urlparse(self.path)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if u.path == "/api/run":
                return self.send(200, {"id": start_job(body)})
            if u.path == "/api/cancel":
                job = JOBS.get(body.get("id"))
                if job and job["state"] == "running":
                    job["cancelled"] = True
                    os.killpg(os.getpgid(job["proc"].pid), signal.SIGTERM)
                return self.send(200, {"ok": True})
            if u.path == "/api/score":
                if not safe_id(body.get("id", "")):
                    return self.send(404, {"error": "bad id"})
                return self.send(200, score(body["id"], body.get("points", [])))
            if u.path == "/api/delete":
                rid = body.get("id", "")
                if safe_id(rid) and not rid.startswith("saved-") and rid != ACTIVE["id"]:
                    shutil.rmtree(run_dir(rid), ignore_errors=True)
                    JOBS.pop(rid, None)
                return self.send(200, {"ok": True})
            if u.path == "/api/lab/start":
                return self.send(200, {"id": lab_start(body)})
            if u.path == "/api/lab/cancel":
                LAB["cancel"] = True
                if LAB.get("proc") and LAB["proc"].poll() is None:
                    os.killpg(os.getpgid(LAB["proc"].pid), signal.SIGTERM)
                return self.send(200, {"ok": True})
            return self.send(404, {"error": "not found"})
        except (ValueError, RuntimeError) as e:
            return self.send(400, {"error": str(e)})
        except Exception as e:
            return self.send(500, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}"
    print(f"FloodWatch GUI running at {url}  (Ctrl+C to stop)")
    if a.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
