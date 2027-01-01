"""CalculiX (MKL PARDISO) against fastsolve on the CPU and on the graphics card, over six kinds of analysis.

Every deck is built here from the builders of this folder and of ../tests, in a temporary directory. All programs get the same deck
and the same number of threads. Writes overnight_benchmark_results.json, .csv and OVERNIGHT_BENCHMARK.md next to this file.

Usage:
    python fastsolve/bench/overnight_bench.py                       # everything, 10 to 20 minutes
    python fastsolve/bench/overnight_bench.py --cases lin_37k,...   # some cases, printed only
    python fastsolve/bench/overnight_bench.py --report              # .csv and .md again from the .json
"""
import argparse
import csv
import ctypes
import datetime
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "tests")]
sys.dont_write_bytecode = True

import bench_buckle
import bench_modal
import bench_nl
import bench_thermal
from block import build_block_mesh, fmt_set

CCX = os.environ.get("CCX") or os.environ.get("FASTSOLVE_CCX") or shutil.which("ccx") or "ccx"
CPU = os.path.join(ROOT, "build", "fastsolve.exe")
OCL = os.path.join(ROOT, "ocl", "build", "fastsolve_ocl.exe")
OUT = {k: os.path.join(HERE, n) for k, n in (("json", "overnight_benchmark_results.json"), ("csv", "overnight_benchmark_results.csv"), ("md", "OVERNIGHT_BENCHMARK.md"))}

# Without these the card is left out below a size that depends on the analysis, and small nonlinear systems go to a direct solver on the CPU
FORCE = {"FS_NL_GPU": "1", "FS_NL_GPU_MIN": "0", "FS_NL_GPU_MIN_CONTACT": "0", "FS_NL_GPU_WAIT": "60", "FS_NL_DIRECT": "0", "FS_DIRECT_MAX": "0",
         "FS_OCL_MIN": "0", "FS_MODAL_OCL": "1", "FS_BUCKLE_OCL": "1", "FS_THERMAL_OCL": "1"}
SOLVERS = {  # program, its flags, its environment
    "ccx": (CCX, ["-i", "job"], {}),
    "cpu": (CPU, ["--backend", "cpu"], {}),
    "gpu": (OCL, ["--backend", "ocl"], FORCE),
    "gpu_auto": (OCL, ["--backend", "ocl"], {"FS_NL_GPU": "1"}),
}
TITLE = {"ccx": "CalculiX", "cpu": "fastsolve CPU", "gpu": "fastsolve GPU (forced)", "gpu_auto": "fastsolve GPU (size rule)"}
CATEGORIES = {"linear": "Linear static", "modal": "Natural frequencies", "buckling": "Buckling", "thermal": "Heat", "nonlinear": "Nonlinear", "coupled": "Coupled"}


# ---------------------------------------------------------------- decks

def linear(nx, ny, nz):
    nodes, elems, nid, _, gy, gz, faces, _, _ = build_block_mesh(nx, ny, nz, 10.0, 3.0, 3.0)
    return ("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems + "*NSET, NSET=FIX\n" + fmt_set([nid(0, j, k) for j in range(gy) for k in range(gz)])
            + "*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n*BOUNDARY\nFIX, 1, 3\n*STEP\n*STATIC\n*DLOAD\n"
            + "".join(f"{e}, P{f}, 1.0\n" for e, f in faces["zmax"]) + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")


def buckle(*size):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "b.inp")
        bench_buckle.build_deck(p, *size, 1.0, 1.2, 10.0, -0.8, 5)
        return open(p).read()


def with_output(deck, node, element):
    return deck.replace("*END STEP", f"*NODE FILE, FREQUENCY=1000\n{node}\n*EL FILE, FREQUENCY=1000\n{element}\n*END STEP")


def nonlinear(name, element="S"):
    with tempfile.TemporaryDirectory() as d:
        bench_nl.CACHE_DIR = d
        return with_output(open(bench_nl.ensure_decks()[name]).read(), "U", element)


def plastic(nx, ny, nz):
    """The deck plastic_25k of bench_nl.py on another mesh."""
    nodes, elems, nid, gx, gy, gz, _, _, _ = build_block_mesh(nx, ny, nz, 10.0, 1.0, 1.0)
    end = lambda i: [nid(i, j, k) for j in range(gy) for k in range(gz)]
    tip = end(gx - 1)
    return with_output("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems + "*NSET, NSET=FIX\n" + fmt_set(end(0))
                       + "*AMPLITUDE, NAME=CYC\n0.0, 0.0, 0.8, 1.0, 1.0, 0.6\n*MATERIAL, NAME=STEEL\n*ELASTIC\n200000.0, 0.3\n*PLASTIC\n250.0, 0.0\n350.0, 0.05\n450.0, 0.2\n"
                       + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n*BOUNDARY\nFIX, 1, 3\n*STEP, NLGEOM, INC=100\n*STATIC\n0.2, 1.0, 1e-5, 0.2\n*CLOAD, AMPLITUDE=CYC\n"
                       + "".join(f"{n}, 3, {-7.5 / len(tip):.12g}\n" for n in tip) + "*END STEP\n", "U", "S, PEEQ")


def heated_block(nx, ny, nz):
    """Heat and stress in one step over time: a block held at both ends is heated on its top until it yields."""
    nodes, elems, nid, gx, gy, gz, faces, n, _ = build_block_mesh(nx, ny, nz, 40.0, 16.0, 16.0)
    ends = [nid(i, j, k) for i in (0, gx - 1) for j in range(gy) for k in range(gz)]
    top = [nid(i, j, gz - 1) for i in range(gx) for j in range(gy)]
    return ("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems + "*NSET, NSET=NALL\n" + fmt_set(range(1, n + 1)) + "*NSET, NSET=ENDS\n" + fmt_set(ends)
            + "*NSET, NSET=TOP\n" + fmt_set(sorted(set(top) - set(ends))) + "*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*EXPANSION, ZERO=20\n1.2e-5\n"
            + "*PLASTIC\n240.0, 0.0\n300.0, 0.02\n400.0, 0.15\n*CONDUCTIVITY\n45.0\n*SPECIFIC HEAT\n4.8e8\n*DENSITY\n7.85e-9\n*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
            + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20\n*AMPLITUDE, NAME=WARM\n0, 20, 10, 220, 20, 220\n*BOUNDARY\nENDS, 1, 3\n"
            + "*STEP, INC=400\n*UNCOUPLED TEMPERATURE-DISPLACEMENT\n2.0, 20.0, 1e-5, 2.0\n*BOUNDARY\nENDS, 11, 11, 20\n*BOUNDARY, AMPLITUDE=WARM\nTOP, 11, 11, 1\n"
            + "*NODE FILE, FREQUENCY=1000\nU, NT\n*EL FILE, FREQUENCY=1000\nS, PEEQ\n*END STEP\n")


def bolted():
    from test_multiphysics import BACK, HOT, joint
    return joint([HOT, BACK], True)[0].replace("\nS\n*END STEP", "\nS, PEEQ\n*END STEP")


def two_bolts():
    from test_multiphysics_stress import LOADS, two_bolts as build
    return build("SURFACE", (0.5, 0.25, 0.1), LOADS)[0]


def pad(flow):
    from test_multiphysics_stress import rib_on_pad
    if flow:
        return rib_on_pad("SURFACE", None, 0, springs=False, tie=False, flow="steady", side_load=4000.0, stiffness=5e3)[0]
    return rib_on_pad("SURFACE", (0.5, 0.25, 0.25), 1, springs=False, tie=False)[0]


CASES = [  # name, category, what it is, deck
    ("lin_small", "linear", "block under pressure, linear", lambda: linear(24, 8, 8)),
    ("lin_medium", "linear", "block under pressure, linear", lambda: linear(32, 14, 14)),
    ("lin_large", "linear", "block under pressure, linear", lambda: linear(50, 21, 21)),
    ("modal_small", "modal", "cantilever, 10 modes", lambda: bench_modal.make_cantilever_deck(24, 8, 8, 100.0, 24.0, 20.0, 10)),
    ("modal_medium", "modal", "cantilever, 10 modes", lambda: bench_modal.make_cantilever_deck(38, 12, 12, 100.0, 24.0, 20.0, 10)),
    ("modal_large", "modal", "cantilever, 10 modes", lambda: bench_modal.make_cantilever_deck(56, 17, 17, 100.0, 24.0, 20.0, 10)),
    ("buckle_small", "buckling", "column, 5 modes", lambda: buckle(6, 6, 48)),
    ("buckle_medium", "buckling", "column, 5 modes", lambda: buckle(9, 9, 84)),
    ("buckle_large", "buckling", "column, 5 modes", lambda: buckle(13, 13, 104)),
    ("heat_steady_small", "thermal", "steady, linear, film and flux", lambda: with_output(bench_thermal.make_steady_lin(24, 16, 16), "NT", "HFL")),
    ("heat_steady_large", "thermal", "steady, linear, orthotropic, film and flux", lambda: with_output(bench_thermal.make_steady_lin(40, 27, 27, True), "NT", "HFL")),
    ("heat_radiation", "thermal", "steady, radiation, conductivity by temperature", lambda: with_output(bench_thermal.make_steady_nl_rad(26, 17, 16), "NT", "HFL")),
    ("heat_transient", "thermal", "60 fixed time steps, film and flux", lambda: with_output(bench_thermal.make_trans_dir(24, 16, 16), "NT", "HFL")),
    ("bend_small", "nonlinear", "cantilever bent by a third of its length (NLGEOM)", lambda: nonlinear("cantilever_25k")),
    ("bend_large", "nonlinear", "cantilever bent by a third of its length (NLGEOM)", lambda: nonlinear("cantilever_100k")),
    ("rubber", "nonlinear", "two Neo-Hooke rubbers stretched by 25 % (NLGEOM)", lambda: nonlinear("neohookean_40k")),
    ("yield_small", "nonlinear", "cantilever, J2 plasticity, load and part unload (NLGEOM)", lambda: plastic(28, 6, 6)),
    ("yield_large", "nonlinear", "cantilever, J2 plasticity, load and part unload (NLGEOM)", lambda: plastic(48, 9, 9)),
    ("contact_friction", "nonlinear", "two blocks, contact with friction", lambda: nonlinear("contact_fric_20k")),
    ("bolt_joint", "coupled", "one preloaded bolt, contact, friction, heat, J2, NLGEOM, 3 steps", bolted),
    ("two_bolts", "coupled", "two preloaded bolts, one oblique, contact, friction, heat, J2, NLGEOM, 3 steps", two_bolts),
    ("hot_pad", "coupled", "pad pressed on a block, friction, heat, J2, NLGEOM, 3 steps", lambda: pad(False)),
    ("heat_stress_time", "coupled", "uncoupled temperature-displacement over time, J2", lambda: heated_block(18, 8, 8)),
    ("heat_stress_contact", "coupled", "uncoupled temperature-displacement, steady, heat through a contact with friction, J2", lambda: pad(True)),
]


def mesh(deck):
    """The nodes in the order of the deck, those the solid elements use, and the number of solid elements."""
    order, used, n_el, on = [], set(), 0, None
    for ln in deck.splitlines():
        if ln.startswith("*"):
            on = "n" if ln.strip() == "*NODE" else "e" if ln.startswith("*ELEMENT") and "C3D10" in ln else None
        elif on == "n":
            order.append(int(ln.split(",", 1)[0]))
        elif on == "e":
            used.update(map(int, ln.split(",")[1:]))
            n_el += 1
    return order, np.array(sorted(used)), n_el


# ---------------------------------------------------------------- one run

class MemoryCounters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
    _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(k, ctypes.c_size_t) for k in ("peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile")]


def measured(cmd, cwd, env, timeout):
    """Wall time and peak memory of a command. The memory is polled every 50 ms over the process tree; Windows keeps the peak of
    the process itself after it has ended, which also covers runs shorter than a poll."""
    peak, stop, log = [0], threading.Event(), os.path.join(cwd, "log.txt")
    free = psutil.virtual_memory().available
    with open(log, "w") as f:
        t0 = time.perf_counter()
        p = psutil.Popen(cmd, cwd=cwd, env={**os.environ, **env}, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)

        def poll():
            while not stop.is_set():
                try:
                    peak[0] = max(peak[0], sum(q.memory_info().rss for q in [p] + p.children(recursive=True)))
                except psutil.Error:
                    pass
                stop.wait(0.05)
        th = threading.Thread(target=poll)
        th.start()
        late = False
        try:
            p.wait(timeout)
        except psutil.TimeoutExpired:
            late = True
        except subprocess.TimeoutExpired:
            late = True
        wall = time.perf_counter() - t0
        if late:  # only what this run started
            for q in p.children(recursive=True) + [p]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            p.wait()
        stop.set()
        th.join()
    c = MemoryCounters(cb=ctypes.sizeof(MemoryCounters))
    get = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    known = get(int(p._handle), ctypes.byref(c), c.cb)
    mb = lambda b: round(b / 2 ** 20, 1)
    return dict(rc=p.returncode, late=late, wall_s=round(wall, 4), peak_rss_mb=mb(max(peak[0], c.peak_ws if known else 0)), peak_commit_mb=mb(c.peak_pagefile) if known else None,
                free_ram_before_mb=mb(free)), open(log, encoding="utf-8", errors="replace").read()


def verdict(m, log, complete):
    """ok, timeout, oom, unsupported or error, and why."""
    if m["late"]:
        return "timeout", "stopped at the time limit"
    if m["rc"] == 0 and complete:
        return "ok", None
    lines = [ln.strip() for ln in log.splitlines() if ln.strip()]
    why = next((ln for ln in lines if re.search(r"@reason|\*ERROR|error|unsupported|not supported", ln, re.I)), lines[-1] if lines else "no output")
    code = m["rc"] & 0xFFFFFFFF
    known = {0xC0000374: "the program damaged its heap", 0xC0000005: "access violation", 0xC0000409: "stack overrun"}.get(code)
    why = f"exit code {code if code < 256 else hex(code)}: {known or why[:240]}"
    if re.search(r"unsupported|not supported", why, re.I):
        return "unsupported", why
    # CalculiX also reports a damaged heap as a lack of memory: that is no oom
    return ("oom" if re.search(r"memory|alloc", why, re.I) and (m["peak_commit_mb"] or 0) > 2000 else "error"), why


def run(solver, kind, deck, threads, timeout, diagnose=False):
    """One run in a directory of its own. Returns (record, results, log)."""
    exe, flags, env = SOLVERS[solver]
    with tempfile.TemporaryDirectory(prefix="fs-night-", ignore_cleanup_errors=True) as d:
        at = lambda n: os.path.join(d, n)
        with open(at("job.inp"), "w", newline="\n") as f:
            f.write(deck)
        n = str(threads)
        env = {**env, "OMP_NUM_THREADS": n}
        if solver == "ccx":
            env.update(CCX_NPROC_EQUATION_SOLVER=n, CCX_NPROC_STIFFNESS=n)
            m, log = measured([exe, *flags], d, env, timeout)
            frd = at("job.frd")
            complete = os.path.exists(frd) and b"9999" in open(frd, "rb").read()[-200:] if kind != "buckling" else True
            status, why = verdict(m, log, complete)
            res = read_ccx(kind, d) if status == "ok" else None
            if status == "ok" and not res:
                status, why, res = "error", "no results in the output files", None
            m.update(status=status, reason=why)
            t = re.findall(r"Total CalculiX Time:\s*([\d.]+)", log)
            m["solver_s"] = float(t[-1]) if t else None
            if os.path.exists(at("job.sta")):
                m["increments"], m["iterations"] = increments(at("job.sta"))
        else:
            args = [*flags, "--threads", n, "--json", "o.json", *(["--verbose"] if diagnose else [])]
            if kind == "thermal":  # with a job file a run that is heat alone writes no report
                args = ["job.inp", *args, "--write-t", "t.bin", "--write-hfl", "h.bin"]
            else:
                must = {"modal": ["displacement"], "buckling": ["displacement"]}.get(kind, ["displacement", "stress"] + ["temperature"] * ("TEMPERATURE-DISPLACEMENT" in deck))
                with open(at("job.json"), "w") as f:
                    json.dump(dict(format=1, deck="job.inp", result="job.res", must=must, want=["plastic_strain"] * ("PEEQ" in deck), threads=threads), f)
                args += ["--job", "job.json"]
            m, log = measured([exe, *args], d, {**env, **({"FS_NL_TRACE": "1", "FS_TH_PROF": "1"} if diagnose else {})}, timeout)
            j = json.load(open(at("o.json"))) if os.path.exists(at("o.json")) else {}
            status, why = verdict(m, log, bool(j))
            res = read_fast(kind, d, j) if status == "ok" else None
            m.update(status=status, reason=why, solver_s=j.get("t_total"), increments=sum(j["increments_per_step"]) if j.get("increments_per_step") else None,
                     iterations=j.get("newton_iters"), linear_iterations=j.get("iters"), report={k: v for k, v in j.items() if isinstance(v, (int, float, str)) and k != "deck"})
        m.pop("late")
    return m, res, log


def increments(sta):
    """Increments done and all equilibrium iterations of CalculiX."""
    rows = [ln.split() for ln in open(sta) if re.match(r"\s*\d+\s+\d+\s+\d+", ln)]
    return len({(r[0], r[1]) for r in rows}), sum(int(r[3]) for r in rows)


# ---------------------------------------------------------------- results: {"modes": values} or {field: [(nodes, values) per step]}

FIELDS = {"DISP": "displacement", "STRESS": "stress", "PE": "plastic_strain", "NDTEMP": "temperature", "FLUX": "heat_flux"}


def read_ccx(kind, d):
    if kind == "modal":
        return {"modes": bench_modal.parse_ccx_dat_eigs(os.path.join(d, "job.dat"))[1]}
    if kind == "buckling":
        return {"modes": bench_buckle.parse_dat_factors(os.path.join(d, "job.dat"))}
    from test_app_decks import read_frd
    return {FIELDS[k]: v for k, v in read_frd(os.path.join(d, "job.frd")).items() if k in FIELDS}


def read_fast(kind, d, j):
    if kind in ("modal", "buckling"):
        key = "buckling_factors" if kind == "buckling" else next(k for k in ("frequencies_hz", "freq_hz", "hz", "frequencies") if k in j)
        return {"modes": j[key]}
    if kind == "thermal":
        order = np.array(mesh(open(os.path.join(d, "job.inp")).read())[0])
        T, q = (np.fromfile(os.path.join(d, n)) for n in ("t.bin", "h.bin"))
        return {"temperature": [(order, T.reshape(-1, len(order))[-1][:, None])], "heat_flux": [(order, q.reshape(-1, len(order), 3)[-1])]}
    from test_app_decks import read_res
    out = {}
    for (name, step, *_), v in sorted(read_res(os.path.join(d, "job.res")).items(), key=lambda x: x[0]):
        if name in FIELDS.values():
            ids = np.array(sorted(v))
            out.setdefault(name, []).append((ids, np.array([np.atleast_1d(v[i]) for i in ids.tolist()])))
    return out


def mises(s):
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3:6] ** 2).sum(1))[:, None]


def difference(ref, res, used):
    """The worst step of every measure, as shares of the largest value of the reference. rms: of the difference over all nodes."""
    if "modes" in ref:
        a, b = ref["modes"], res["modes"]
        n = min(len(a), len(b))
        out = {"modes_compared": n, "mode_max": float(max(abs(y - x) / abs(x) for x, y in zip(a[:n], b[:n]))), "mode_first": abs(b[0] - a[0]) / abs(a[0])}
        return {**out, "main": out["mode_max"]}
    out = {}
    for field, short in (("displacement", "u"), ("stress", "vm"), ("temperature", "T"), ("heat_flux", "q"), ("plastic_strain", "peeq")):
        if field not in ref or field not in res:
            continue
        A, B = ref[field], res[field]
        if len(A) != len(B):
            out[f"{short}_steps"] = f"{len(A)} and {len(B)} results, the last compared"
            A, B = A[-1:], B[-1:]
        for (ia, a), (ib, b) in zip(A, B):
            ids = used[np.isin(used, ia) & np.isin(used, ib)]
            order = lambda i: np.argsort(i)[np.searchsorted(np.sort(i), ids)]
            a, b = a[order(ia)], b[order(ib)]
            if field == "stress":
                a, b = mises(a), mises(b)
            n = min(a.shape[1], b.shape[1], 3)  # CalculiX adds the size of a vector as a fourth column
            a, b = a[:, :n], b[:, :n]
            top = np.abs(a).max()
            if top < 1e-12:
                continue
            new = {"max": np.abs(b - a).max() / top, "rms": math.sqrt(((b - a) ** 2).mean()) / top}
            if n == 1:
                new["peak"] = abs(np.abs(b).max() - top) / top
            for k, v in new.items():
                out[f"{short}_{k}"] = max(out.get(f"{short}_{k}", 0.0), float(v))
    out["main"] = out.get("u_max", out.get("T_max"))
    return out


# ---------------------------------------------------------------- did the card do the work

def engaged(kind, log):
    """(yes, partly or no, the sign of it in the log)"""
    find = lambda pat: re.findall(pat, log)
    if kind == "linear":
        n = len(find(r"\(ocl\d*\)"))
        return ("yes" if n else "no"), f"{n} iterations on the card"
    if kind == "modal":
        a = find(r"steps on AMD[^\n]*") + find(r"modal: AMD[^\n]*")
        return ("yes" if a else "no"), a[0][:120] if a else "all on the CPU"
    if kind == "buckling":
        n = sum(map(int, find(r"(\d+) steps on the device")))
        return ("yes" if n else "no"), f"{n} steps on the card"
    n = sum(map(int, find(r"thermal gpu: [^\n]*?solves=(\d+)")))
    if kind == "thermal":
        return ("yes" if n else "no"), f"{n} linear solves on the card"
    k, back = len(find(r"\[G\] (?:cg|gmres) float\d+: \d+ iterations")), len(find(r"back to the host"))
    return ("partly" if k and back else "yes" if k or n else "no"), f"{k} linear solves on the card" + f", {back} went back to the CPU" * bool(back) + f", {n} of heat" * bool(n)


# ---------------------------------------------------------------- the suite

def display_path(p):
    repo, ap = os.path.abspath(os.path.dirname(ROOT)), os.path.abspath(p)
    try:
        if os.path.commonpath([ap, repo]) == repo:
            return os.path.relpath(ap, repo).replace("\\", "/")
    except ValueError:
        pass
    parts = ap.replace("\\", "/").split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else os.path.basename(ap)


def environment(threads, a):
    ps = lambda c: subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True).stdout.strip()
    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    stamp = lambda p: datetime.datetime.fromtimestamp(os.path.getmtime(p)).astimezone().isoformat(timespec="seconds")
    native = {n: (re.findall(r"FASTSOLVE_NATIVE:BOOL=(\w+)", open(os.path.join(ROOT, *p, "CMakeCache.txt")).read()) or ["?"])[0] for n, p in (("cpu", ("build",)), ("ocl", ("ocl", "build")))}
    v = subprocess.run([CCX, "-v"], capture_output=True, text=True).stdout
    return dict(
        timestamp=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), git_head=git("rev-parse", "HEAD"), git_head_date=git("log", "-1", "--format=%cI"),
        git_changed_sources=git("status", "--short", "--", "src", "ocl"), os=ps("(Get-CimInstance Win32_OperatingSystem).Caption") + " " + platform.version(), python=platform.python_version(),
        cpu=ps("(Get-CimInstance Win32_Processor).Name"), physical_cores=psutil.cpu_count(False), logical_cores=psutil.cpu_count(), ram_gb=round(psutil.virtual_memory().total / 2 ** 30, 1),
        free_ram_at_start_gb=round(psutil.virtual_memory().available / 2 ** 30, 1), cpu_load_at_start_pct=psutil.cpu_percent(2), power_plan=ps("powercfg /getactivescheme").split("(")[-1].strip(")"),
        gpu="AMD Radeon RX 6700S", gpu_vram_gb=4, gpu_api="OpenCL", gpu_driver=ps("(Get-CimInstance Win32_VideoController | Where-Object Name -like '*6700S*').DriverVersion"),
        ccx_version=(re.findall(r"[Vv]ersion\s*([\d.]+)", v) or ["?"])[0], fastsolve_native=native, threads=threads, timeout_s=a.timeout, fastsolve_tol="1e-6 (default)",
        ccx_env={"OMP_NUM_THREADS": threads, "CCX_NPROC_EQUATION_SOLVER": threads, "CCX_NPROC_STIFFNESS": threads},
        solvers={k: dict(path=display_path(p), flags=" ".join(f), env=e, built=stamp(p)) for k, (p, f, e) in SOLVERS.items()})


def suite(a):
    chosen = [c for c in CASES if not a.cases or c[0] in a.cases.split(",")]
    env = environment(a.threads, a)
    print(json.dumps(env, indent=1), flush=True)
    warm = [run("gpu", "linear", linear(6, 3, 3), a.threads, 60)[0]["wall_s"] for _ in range(2)]
    run("cpu", "linear", linear(6, 3, 3), a.threads, 60), run("ccx", "linear", linear(6, 3, 3), a.threads, 60)
    env["gpu_warmup_wall_s"] = warm
    t0, rows = time.perf_counter(), []
    for name, kind, what, build in chosen:
        deck = build()
        _, used, n_el = mesh(deck)
        row = dict(name=name, category=kind, what=what, nodes=len(used), elements=n_el, dof=len(used) * (1 if kind == "thermal" else 3), runs={})
        res = {}
        for s in SOLVERS:
            tries = []
            for _ in range(a.reps):
                m, r, _log = run(s, kind, deck, a.threads, a.timeout)
                tries.append(m)
                res[s] = res.get(s) or r
                if m["status"] != "ok" or (s == "ccx" and m["wall_s"] > 15):
                    break
            good = [m for m in tries if m["status"] == "ok"]
            best = sorted(good, key=lambda m: m["wall_s"])[(len(good) - 1) // 2] if len(good) == len(tries) else tries[-1]  # the median run
            row["runs"][s] = {**best, "wall_all_s": [m["wall_s"] for m in tries], "peak_rss_mb": max(m["peak_rss_mb"] for m in tries)}
            if s.startswith("gpu"):
                m, _r, log = run(s, kind, deck, a.threads, a.timeout, diagnose=True)
                yes, sign = engaged(kind, log)
                wait = re.findall(r"\[G\] waited (\d+) ms", log)
                row["runs"][s].update(card=yes, card_sign=sign, device_start_s=(best.get("report") or {}).get("t_init") or (int(wait[0]) / 1000 if wait else None))
                if yes == "no" and a.show:
                    print("\n".join(ln[:200] for ln in log.splitlines() if re.search("GPU|gpu|device|CPU|host|\\[G\\]", ln))[:1500])
        diff = lambda x, y: difference(res[x], res[y], used) if res.get(x) and res.get(y) else None
        row["accuracy"] = {"cpu_vs_ccx": diff("ccx", "cpu"), "gpu_vs_ccx": diff("ccx", "gpu"), "gpu_vs_cpu": diff("cpu", "gpu"), "gpu_auto_vs_cpu": diff("cpu", "gpu_auto")}
        if kind in ("modal", "buckling"):
            row["modes"] = {s: r["modes"] for s, r in res.items() if r}
        w = {s: r["wall_s"] for s, r in row["runs"].items() if r["status"] == "ok"}
        row["speedup"] = {f"{y}_over_{x}": round(w[x] / w[y], 3) for x, y in (("ccx", "cpu"), ("ccx", "gpu"), ("ccx", "gpu_auto"), ("cpu", "gpu")) if x in w and y in w}
        rows.append(row)
        if a.save:
            save("json", json.dumps(dict(metadata=env, cases=rows), indent=1))
        print(f"[{time.perf_counter() - t0:5.0f} s] {name} {row['dof']} | " + " | ".join(f"{s} {r['status']} {r['wall_s']:.2f}s {r['peak_rss_mb']:.0f}MB inc={r.get('increments')} {r.get('card', '')} {r.get('reason') or ''}" for s, r in row["runs"].items())
              + "\n     " + str({k: {q: (float(f"{x:.2e}") if isinstance(x, float) else x) for q, x in v.items()} if v else None for k, v in row["accuracy"].items()}), flush=True)
    return dict(metadata={**env, "suite_wall_s": round(time.perf_counter() - t0, 1), "free_ram_at_end_gb": round(psutil.virtual_memory().available / 2 ** 30, 1), "repetitions": a.reps}, cases=rows)


# ---------------------------------------------------------------- the files

def save(kind, text):
    with open(OUT[kind], "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def write_csv(data):
    """One line per case and program."""
    acc = ("u_max", "u_rms", "vm_max", "vm_rms", "vm_peak", "peeq_max", "T_max", "T_rms", "q_max", "mode_max")
    head = ["case", "category", "description", "dof", "nodes", "elements", "solver", "status", "reason", "runs", "wall_s", "wall_min_s", "solver_s", "peak_rss_mb", "peak_commit_mb", "free_ram_before_mb", "increments",
            "iterations", "linear_iterations", "card_used", "card_sign", "device_start_s", "speedup_vs_ccx", *(f"{k}_vs_ccx" for k in acc), *(f"{k}_vs_cpu" for k in acc)]
    with open(OUT["csv"], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, head, lineterminator="\n")
        w.writeheader()
        for c in data["cases"]:
            for s, r in c["runs"].items():
                A, B = (c["accuracy"].get(f"{s}_vs_{o}") or {} for o in ("ccx", "cpu"))
                w.writerow({**{k: r.get(k) for k in head if k in r}, "case": c["name"], "category": c["category"], "description": c["what"], "dof": c["dof"], "nodes": c["nodes"], "elements": c["elements"], "solver": s,
                            "runs": len(r["wall_all_s"]), "wall_min_s": min(r["wall_all_s"]), "card_used": r.get("card"), "speedup_vs_ccx": c["speedup"].get(f"{s}_over_ccx"),
                            **{f"{k}_vs_ccx": A.get(k) for k in acc}, **{f"{k}_vs_cpu": B.get(k) for k in acc}})


def geomean(v):
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def write_md(data):
    m, cases = data["metadata"], data["cases"]
    kept = re.search(r"<!-- notes -->.*<!-- /notes -->", open(OUT["md"], encoding="utf-8").read(), re.S) if os.path.exists(OUT["md"]) else None
    times = lambda v: "-" if not v else f"{v:.0f}x" if v >= 10 else f"{v:.1f}x" if v >= 1 else f"{v:.2f}x"
    pct = lambda v: "-" if v is None else f"{v:.1e}"
    cell = lambda r: f"{r['wall_s']:.2f}" if r["status"] == "ok" else f"{r['status']} ({r['wall_s']:.0f} s)" if r["status"] == "timeout" else r["status"]
    t = ["# CalculiX against fastsolve on the CPU and the GPU", "",
         f"Measured {m['timestamp'][:16].replace('T', ' ')} at commit `{m['git_head'][:9]}`, {len(cases)} cases, {m['suite_wall_s'] / 60:.0f} minutes. Written by `overnight_bench.py`; every number is in `overnight_benchmark_results.json`, a flat table in `overnight_benchmark_results.csv`.", "",
         "## Summary", "", "How many times faster, by the wall time of the whole program. Geometric mean over the cases of a kind, the range in brackets.", "",
         "| Kind | Cases | CPU against CalculiX | GPU against CalculiX | GPU with size rule against CalculiX | GPU against CPU |", "|---|---|---|---|---|---|"]
    for k, title in [*CATEGORIES.items(), (None, "**All**")]:
        C = [c for c in cases if k in (None, c["category"])]
        row = [title, str(len(C))]
        for key in ("cpu_over_ccx", "gpu_over_ccx", "gpu_auto_over_ccx", "gpu_over_cpu"):
            v = [c["speedup"][key] for c in C if key in c["speedup"]]
            row.append(f"{times(geomean(v))} ({times(min(v))} to {times(max(v))})" if v else "-")
        t.append("| " + " | ".join(row) + " |")
    bad = [f"- {c['name']}, {TITLE[s]}: **{r['status']}**, {r['reason']}" for c in cases for s, r in c["runs"].items() if r["status"] != "ok"]
    t += ["", "Below 1x means slower. \"GPU\" is forced onto the card at every size; \"size rule\" is what the program does by itself.", "", "Runs without a result:", "", *(bad or ["- none"]), "",
          kept[0] if kept else "<!-- notes -->\n<!-- /notes -->", "", "## Times and memory", "",
          "Wall time in seconds (median), peak memory of the process in MB. \"Card\": did the graphics card do linear solves in the forced run / with the size rule.", ""]
    for k, title in CATEGORIES.items():
        t += [f"### {title}", "", "| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cases:
            if c["category"] == k:
                R = c["runs"]
                inc = " / ".join(str(R[s].get("increments") or "-") for s in ("ccx", "cpu", "gpu"))
                t.append(f"| {c['name']} | {c['dof']:,} | " + " | ".join(cell(R[s]) for s in SOLVERS) + f" | {times(c['speedup'].get('cpu_over_ccx'))} | {times(c['speedup'].get('gpu_over_cpu'))} | "
                         + " | ".join(f"{R[s]['peak_rss_mb']:,.0f}" for s in ("ccx", "cpu", "gpu")) + f" | {inc if k in ('nonlinear', 'coupled', 'thermal') else '-'} | {R['gpu']['card']} / {R['gpu_auto']['card']} |")
        t += ["", *(f"- {c['name']}: {c['what']}" for c in cases if c["category"] == k), ""]
    t += ["## Accuracy", "", "Largest difference at any node in the worst load step, as a share of the largest value in the model. Stress is von Mises, for heat the first column is the temperature, for frequencies and buckling factors it is the worst mode. RMS is over all nodes.", "",
          "| Case | CPU to CalculiX | RMS | Stress | Stress RMS | Highest stress | Plastic strain | GPU to CalculiX | GPU to CPU | GPU to CPU, stress |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        A, G, H = (c["accuracy"][k] or {} for k in ("cpu_vs_ccx", "gpu_vs_ccx", "gpu_vs_cpu"))
        t.append(f"| {c['name']} | {pct(A.get('main'))} | {pct(A.get('u_rms', A.get('T_rms')))} | " + " | ".join(pct(A.get(k)) for k in ("vm_max", "vm_rms", "vm_peak", "peeq_max")) + f" | {pct(G.get('main'))} | {pct(H.get('main'))} | {pct(H.get('vm_max'))} |")
    env = m["solvers"]["gpu"]["env"]
    t += ["", "## How it was measured", "", f"- Computer: {m['cpu']}, {m['physical_cores']} cores / {m['logical_cores']} threads, {m['ram_gb']} GB RAM ({m['free_ram_at_start_gb']} GB free at the start, {m['free_ram_at_end_gb']} GB at the end), {m['gpu']} with {m['gpu_vram_gb']} GB ({m['gpu_api']}, driver {m['gpu_driver']}), {m['os']}, power plan {m['power_plan']}.",
          f"- Threads: {m['threads']} for all programs, one per core. CalculiX: " + ", ".join(f"`{k}={v}`" for k, v in m["ccx_env"].items()) + "; fastsolve: `--threads`.",
          f"- CalculiX {m['ccx_version']} with MKL PARDISO: `{m['solvers']['ccx']['path']}`, `-i job`.",
          f"- fastsolve: `{m['solvers']['cpu']['path']}`, `--backend cpu`, and `{m['solvers']['gpu']['path']}`, `--backend ocl`. Tolerance {m['fastsolve_tol']}. Both built with `FASTSOLVE_NATIVE={m['fastsolve_native']['cpu']}` / `{m['fastsolve_native']['ocl']}` at {m['solvers']['cpu']['built'][:16]} and {m['solvers']['gpu']['built'][:16]}.",
          "- GPU forced: " + " ".join(f"`{k}={v}`" for k, v in env.items()) + ". Size rule: only `FS_NL_GPU=1`.",
          f"- Every case ran {m['repetitions']} times and the median counts; CalculiX once where a run took over 15 s. Limit per run {m['timeout_s']:.0f} s. One program at a time.",
          f"- Before the first case every program solved a tiny block; the GPU program twice ({', '.join(str(x) for x in m['gpu_warmup_wall_s'])} s), so its compiled kernels are in the driver's cache. Every timed GPU run still starts the device anew.",
          "- Wall time is the whole process: reading the deck, solving, writing the results. CalculiX writes text, fastsolve a binary file. Memory is the higher of a 50 ms poll of the process tree and the peak that Windows keeps. Memory on the card is not in it.",
          "- Whether the card worked was read from the log of a separate run that was not timed.", "- All decks and outputs were in temporary directories. Again: `python fastsolve/bench/overnight_bench.py`."]
    save("md", "\n".join(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases")
    p.add_argument("--threads", type=int, default=psutil.cpu_count(False))
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--show", action="store_true", help="the log of a run that left the card out")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    a.save = not a.cases
    data = json.load(open(OUT["json"], encoding="utf-8")) if a.report else suite(a)
    if a.save:
        save("json", json.dumps(data, indent=1))
        write_csv(data)
        write_md(data)
