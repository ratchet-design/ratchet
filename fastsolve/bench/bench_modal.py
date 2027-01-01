"""Modal (*FREQUENCY) solver benchmark & parity suite: fastsolve vs CalculiX.

Usage:
    python fastsolve/bench/bench_modal.py [--threads 8] [--tol 1e-6] [--runs 1]
                                          [--cases c1,c2] [--no-ccx] [--ccx PATH] [--verbose]
                                          [--save-ref] [--check-ref]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from block import APP_CCX, build_block_mesh, fmt_set

HERE = os.path.dirname(os.path.abspath(__file__))
FASTSOLVE_DIR = os.path.abspath(os.path.join(HERE, ".."))
EXE = os.path.join(FASTSOLVE_DIR, "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
CACHE_DIR = os.path.join(FASTSOLVE_DIR, "build", "modal_bench_decks")
REF_PATH = os.path.join(CACHE_DIR, "modal_ref_baseline.json")

DEFAULT_CASES = [
    "2.5mm-20m",
    "freefree-12m",
    "cantilever-modal-01",
    "2.0mm-10m",
]


def check_competing_procs():
    """Verify no competing fastsolve or ccx processes are running before timing."""
    if os.name == "nt":
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process | Where-Object { $_.ProcessName -match 'fastsolve|ccx' } | ForEach-Object { \"$($_.ProcessName):$($_.Id)\" }"],
            capture_output=True, text=True,
        )
        procs = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    else:
        r = subprocess.run(["pgrep", "-a", "-f", "fastsolve|ccx"], capture_output=True, text=True)
        procs = [ln.strip() for ln in r.stdout.splitlines() if ln.strip() and "bench_modal.py" not in ln]
    return procs


def make_cantilever_deck(nx, ny, nz, Lx, Ly, Lz, nev):
    nodes, elems, nid, _, gy, gz, _, _, _ = build_block_mesh(nx, ny, nz, Lx, Ly, Lz)
    xmin = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    return (
        f"*NODE\n{nodes}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}"
        f"*NSET, NSET=FIX\n{fmt_set(xmin)}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n{nev}\n*NODE FILE\nU\n*END STEP\n"
    )


def make_freefree_deck(nx, ny, nz, Lx, Ly, Lz, nev):
    nodes, elems, *_ = build_block_mesh(nx, ny, nz, Lx, Ly, Lz)
    return (
        f"*NODE\n{nodes}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{elems}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*STEP\n*FREQUENCY\n{nev}\n*NODE FILE\nU\n*END STEP\n"
    )


def ensure_case_deck(name):
    """Return (deck_path, n_rigid, desc) for benchmark case."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if name == "cantilever-modal-01":
        p = os.path.join(CACHE_DIR, "cantilever_modal_01.inp")
        if not os.path.exists(p):
            with open(p, "w", encoding="utf-8") as f:
                f.write(make_cantilever_deck(46, 13, 9, 100.0, 26.0, 18.0, 6))
        return p, 0, "Cantilever (~150k DOF, 6m)"
    if name == "2.5mm-20m":
        p = os.path.join(CACHE_DIR, "beam_2p5mm_20m.inp")
        if not os.path.exists(p):
            # 100 x 20 x 10 mm @ h=2.5 mm -> 40x8x4 hexes -> 12,393 nodes (~37k DOF), 6,400 tets, 20 modes
            with open(p, "w", encoding="utf-8") as f:
                f.write(make_cantilever_deck(40, 8, 4, 100.0, 20.0, 10.0, 20))
        return p, 0, "100x20x10mm h=2.5mm (~37k DOF, 20m)"
    if name == "freefree-12m":
        p = os.path.join(CACHE_DIR, "freefree_12m.inp")
        if not os.path.exists(p):
            # 100 x 25 x 15 mm -> 44x11x6 hexes -> 26,611 nodes (~80k DOF), 14,520 tets, 12 modes (6 RB + 6 el)
            with open(p, "w", encoding="utf-8") as f:
                f.write(make_freefree_deck(44, 11, 6, 100.0, 25.0, 15.0, 12))
        return p, 6, "Free-free 100x25x15mm (~80k DOF, 12m)"
    if name == "2.0mm-10m":
        p = os.path.join(CACHE_DIR, "beam_2p0mm_10m.inp")
        if not os.path.exists(p):
            # 100 x 28 x 20 mm @ h=2.0 mm -> 50x14x10 hexes -> 61,509 nodes (~183k free DOF), 35,000 tets, 10m
            with open(p, "w", encoding="utf-8") as f:
                f.write(make_cantilever_deck(50, 14, 10, 100.0, 28.0, 20.0, 10))
        return p, 0, "100x28x20mm h=2.0mm (~183k DOF, 10m)"
    raise ValueError(f"Unknown case: {name}")


def parse_ccx_dat_eigs(dat_path):
    eigs, hz = [], []
    in_eig = False
    with open(dat_path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if "E I G E N V A L U E" in ln and "O U T P U T" in ln:
                in_eig = True
                continue
            if in_eig:
                toks = ln.split()
                if toks and toks[0].isdigit() and len(toks) >= 4:
                    eigs.append(float(toks[1]))
                    hz.append(float(toks[3]))
                elif eigs and toks and not toks[0].isdigit():
                    break
    return eigs, hz


def run_ccx(deck_path, ccx_exe, threads):
    d = tempfile.mkdtemp(prefix="bench-ccx-modal-")
    try:
        # Copy job.inp into temp dir and rewrite relative *INCLUDE paths to absolute paths
        src_dir = os.path.dirname(os.path.abspath(deck_path))
        dst_inp = os.path.join(d, "job.inp")
        out_lines = []
        with open(deck_path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                m = re.match(r"^(\s*\*INCLUDE\s*,\s*INPUT\s*=\s*)(.+?)\s*$", ln, re.IGNORECASE)
                if m:
                    inc_raw = m.group(2).strip().strip('"')
                    inc_abs = os.path.abspath(os.path.join(src_dir, inc_raw))
                    # Copy included file locally so CCX never chokes on spaces/long paths
                    local_inc = os.path.basename(inc_abs)
                    shutil.copy2(inc_abs, os.path.join(d, local_inc))
                    out_lines.append(f"*INCLUDE, INPUT={local_inc}\n")
                else:
                    out_lines.append(ln)
        with open(dst_inp, "w", encoding="utf-8") as f:
            f.writelines(out_lines)

        env = os.environ.copy()
        ccx_dir = os.path.dirname(os.path.abspath(ccx_exe))
        env["PATH"] = ccx_dir + os.pathsep + env.get("PATH", "")
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OMP_DYNAMIC"] = "FALSE"
        env["MKL_DYNAMIC"] = "FALSE"

        t0 = time.perf_counter()
        r = subprocess.run([ccx_exe, "-i", "job"], cwd=d, env=env, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        dat = os.path.join(d, "job.dat")
        if r.returncode != 0 or not os.path.exists(dat):
            raise RuntimeError(f"ccx failed (rc={r.returncode}):\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        eigs, hz = parse_ccx_dat_eigs(dat)
        m_t = re.search(r"Total CalculiX Time:\s*([0-9.eE+-]+)", r.stdout)
        ccx_internal = float(m_t.group(1)) if m_t else wall
        return {
            "wall_s": wall,
            "internal_s": ccx_internal,
            "eigenvalues": eigs,
            "freq_hz": hz,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_fastsolve_bench(deck_path, threads, tol, verbose=False):
    cmd = [EXE, deck_path, "--threads", str(threads), "--tol", str(tol)]
    if verbose:
        cmd.append("--verbose")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"fastsolve failed (rc={r.returncode}):\n{r.stderr}\n{r.stdout}")
    j = json.loads(r.stdout)
    j["wall_s"] = wall
    j["stderr"] = r.stderr
    return j


def max_eig_rel(ev_fs, ev_ref, n_rigid):
    if not ev_ref or len(ev_fs) != len(ev_ref):
        return float("nan")
    rels = []
    for k in range(n_rigid, len(ev_ref)):
        rels.append(abs(ev_fs[k] - ev_ref[k]) / max(abs(ev_ref[k]), 1e-30))
    return max(rels) if rels else 0.0


def main():
    ap = argparse.ArgumentParser(description="Benchmark fastsolve modal solver vs CalculiX")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--runs", type=int, default=1, help="Number of timed fastsolve runs (reports min)")
    ap.add_argument("--cases", type=str, default="")
    ap.add_argument("--ccx", type=str, default=os.environ.get("CCX_MKL") or APP_CCX)
    ap.add_argument("--no-ccx", action="store_true", help="Skip CCX (fastsolve only)")
    ap.add_argument("--verbose", action="store_true", help="Print fastsolve verbose solver stderr")
    ap.add_argument("--save-ref", action="store_true", help="Save CCX reference timings & eigenvalues")
    ap.add_argument("--check-ref", action="store_true", help="Compare against saved CCX reference without re-running CCX")
    ap.add_argument("--ignore-procs", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(EXE):
        sys.exit(f"Missing {EXE}; build fastsolve first.")

    if not args.ignore_procs:
        procs = check_competing_procs()
        if procs:
            sys.exit(f"Competing processes detected (pass --ignore-procs to override): {procs}")

    if args.cases:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        cases = DEFAULT_CASES

    ref_data = {}
    if os.path.exists(REF_PATH):
        with open(REF_PATH, encoding="utf-8") as f:
            ref_data = json.load(f)

    run_ccx_now = (not args.no_ccx) and (not args.check_ref) and os.path.exists(args.ccx)
    print(f"fastsolve modal benchmark | threads={args.threads} | tol={args.tol} | runs={args.runs}")
    if run_ccx_now:
        print(f"CCX reference: {args.ccx}")
    elif args.check_ref and ref_data:
        print(f"Using cached CCX reference: {REF_PATH}")
    print("-" * 124)
    print(f"{'Case':<24} {'DOF':>8} {'Modes':>5} {'Iters':>5} | {'Read':>6} {'Setup':>6} {'Solve':>6} {'FS Tot':>7} | {'CCX(s)':>7} {'Speedup':>8} | {'EigRel':>9}")
    print("-" * 124)

    for name in cases:
        deck_path, n_rigid, desc = ensure_case_deck(name)
        best_fs = None
        for _ in range(max(1, args.runs)):
            j = run_fastsolve_bench(deck_path, args.threads, args.tol, verbose=args.verbose)
            if best_fs is None or j["t_total"] < best_fs["t_total"]:
                best_fs = j

        ccx_res = None
        if run_ccx_now:
            ccx_res = run_ccx(deck_path, args.ccx, args.threads)
            ref_data[name] = ccx_res
        elif name in ref_data:
            ccx_res = ref_data[name]

        fs_tot = best_fs["t_total"]
        fs_read = best_fs["t_read"] + best_fs["t_model"]
        fs_setup = best_fs["t_setup"]
        fs_solve = best_fs["t_solve"]
        ccx_s = ccx_res["wall_s"] if ccx_res else float("nan")
        spd = (ccx_s / fs_tot) if ccx_res else float("nan")
        erel = max_eig_rel(best_fs["eigenvalues"], ccx_res["eigenvalues"], n_rigid) if ccx_res else float("nan")

        ccx_str = f"{ccx_s:7.3f}" if ccx_res else "    n/a"
        spd_str = f"{spd:7.2f}x" if ccx_res else "     n/a"
        erel_str = f"{erel:9.2e}" if ccx_res else "      n/a"
        print(
            f"{name:<24} {best_fs['n_dof']:>8d} {len(best_fs['eigenvalues']):>5d} {best_fs['iters']:>5d} | "
            f"{fs_read:6.3f} {fs_setup:6.3f} {fs_solve:6.3f} {fs_tot:7.3f} | "
            f"{ccx_str} {spd_str} | {erel_str} | {desc}"
        )
        if args.verbose and best_fs.get("stderr"):
            for ln in best_fs["stderr"].splitlines():
                print("   ", ln)

    print("-" * 124)
    if args.save_ref and ref_data:
        with open(REF_PATH, "w", encoding="utf-8") as f:
            json.dump(ref_data, f, indent=2)
        print(f"Saved CCX reference baseline to {REF_PATH}")


if __name__ == "__main__":
    main()
