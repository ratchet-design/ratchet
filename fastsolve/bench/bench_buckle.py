"""Benchmark native matrix-free *BUCKLE in fastsolve vs MKL CCX and SPOOLES CCX.

Usage:
    python fastsolve/bench/bench_buckle.py [--cases col_40k,col_100k,col_200k,plate_200k]
                                           [--nev 4] [--threads N] [--no-spooles] [--no-mkl]
                                           [--repeats 2] [--tol 1e-6] [--buckle-tol 1e-6]
                                           [--gpu]   (instead: fastsolve_ocl --backend ocl vs --backend cpu)
"""
import argparse
import json
import os
import subprocess
import sys
import time

from block import APP_CCX, build_block_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
FASTSOLVE_DIR = os.path.abspath(os.path.join(HERE, ".."))
EXE = os.path.join(FASTSOLVE_DIR, "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
OCL_EXE = os.environ.get("FASTSOLVE_OCL") or os.path.join(FASTSOLVE_DIR, "ocl", "build", "fastsolve_ocl" + (".exe" if os.name == "nt" else ""))
CACHE_DIR = os.path.join(FASTSOLVE_DIR, "build", "buckle_bench_decks")

CCX_MKL = os.environ.get("CCX_MKL", "")  # a CalculiX built with MKL, if you have one
CCX_SPOOLES = APP_CCX

# Cases: (nx, ny, nz, Lx, Ly, Lz, total_fz, default_nev)
# Loads chosen so lambda_1 ~ 2.5-4.0 (squarely inside CCX's accurate [1.5, 8.0] window).
CASES = {
    "col_40k":   (6,  6,  48, 1.0, 1.2, 10.0, -0.8,  4),
    "col_100k":  (8,  8,  72, 1.0, 1.2, 10.0, -0.8,  4),
    "col_200k":  (10, 10, 92, 1.0, 1.2, 10.0, -0.8,  4),
    "plate_200k": (3, 28, 104, 0.4, 4.0, 10.0, -0.08, 4),
    "col_450k":  (14, 14, 106, 1.0, 1.2, 10.0, -0.8, 4),
    "block_200k": (20, 20, 24, 5.0, 5.5, 6.0, -80.0, 4),
    "block_450k": (27, 27, 31, 5.0, 5.5, 6.0, -80.0, 4),
}


def build_deck(path, nx, ny, nz, Lx, Ly, Lz, total_fz, nev):
    nodes, elems, nid, gx, gy, gz, _, _, _ = build_block_mesh(nx, ny, nz, Lx, Ly, Lz)
    used = {int(v) for ln in elems.splitlines() for v in ln.split(",")[1:]}  # the hex centres carry no element
    nodes = [ln for ln in nodes.splitlines(True) if int(ln.split(",", 1)[0]) in used]
    zmin, zmax = ([v for i in range(gx) for j in range(gy) if (v := nid(i, j, k)) in used] for k in (0, gz - 1))

    f_each = total_fz / len(zmax)
    zmin_str = "".join(", ".join(map(str, zmin[i:i + 12])) + "\n" for i in range(0, len(zmin), 12))
    cload_str = "".join(f"{n}, 3, {f_each:.12g}\n" for n in zmax)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("*NODE\n")
        f.writelines(nodes)
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        f.write(elems)
        f.write("*NSET, NSET=ZMIN\n")
        f.write(zmin_str)
        f.write("*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n")
        f.write("*BOUNDARY\nZMIN, 1, 3, 0.\n")
        f.write(f"*STEP\n*BUCKLE\n{nev}\n")
        f.write("*CLOAD\n")
        f.write(cload_str)
        f.write("*NODE FILE\nU\n*END STEP\n")


def parse_dat_factors(dat_path):
    out, on = [], False
    with open(dat_path, encoding="utf-8") as f:
        for line in f:
            if "B U C K L I N G" in line:
                on = True
                continue
            toks = line.split()
            if on and toks and toks[0].isdigit():
                out.append(float(toks[1]))
            elif on and out and toks:
                break
    return out


def run_ccx(ccx_exe, deck_path, label, threads=None):
    work_dir = os.path.join(CACHE_DIR, f"run_{label}_{os.path.splitext(os.path.basename(deck_path))[0]}")
    os.makedirs(work_dir, exist_ok=True)
    job_inp = os.path.join(work_dir, "job.inp")
    with open(deck_path, "rb") as src, open(job_inp, "wb") as dst:
        dst.write(src.read())
    env = os.environ.copy()
    ccx_dir = os.path.dirname(ccx_exe)
    env_root = os.path.abspath(os.path.join(ccx_dir, "..", ".."))
    env["PATH"] = os.pathsep.join([
        ccx_dir,
        os.path.join(env_root, "Library", "mingw-w64", "bin"),
        os.path.join(env_root, "Scripts"),
        env_root,
        env.get("PATH", ""),
    ])
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
    else:
        env.pop("OMP_NUM_THREADS", None)
        env.pop("MKL_NUM_THREADS", None)
    t0 = time.perf_counter()
    r = subprocess.run([ccx_exe, "-i", "job"], cwd=work_dir, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    dat = os.path.join(work_dir, "job.dat")
    if r.returncode != 0 or not os.path.exists(dat):
        return None, dt, f"rc={r.returncode}: {r.stderr[-300:]}"
    facs = parse_dat_factors(dat)
    return facs, dt, None


def run_fastsolve(deck_path, tol, buckle_tol, threads=None, repeats=2, exe=EXE, extra=()):
    cmd = [exe, deck_path, *extra, "--tol", str(tol), "--buckle-tol", str(buckle_tol)]
    if threads:
        cmd += ["--threads", str(threads)]
    best = None
    best_wall = 1e30
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"fastsolve failed: {r.stderr}\n{r.stdout}")
        j = json.loads(r.stdout)
        j["wall"] = wall
        if j["t_total"] < best_wall:
            best_wall = j["t_total"]
            best = j
    return best


def compare_gpu(cases, args):
    """The same program and deck with --backend cpu and --backend ocl, in turns."""
    print(f"{'case':11s} {'n_dof':>7s} {'':3s} {'total':>7s} {'setup':>6s} {'pre':>6s} {'kg':>5s} {'cEig':>6s} {'fEig':>6s} {'p/c/f':>9s} {'gain':>5s} {'eigRel':>8s}")
    for cname, deck_path in cases:
        best = {}
        for _ in range(args.repeats):
            for how in ("cpu", "ocl"):
                r = run_fastsolve(deck_path, args.tol, args.buckle_tol, args.threads or None, 1, OCL_EXE, ("--backend", how))
                if how not in best or r["t_total"] < best[how]["t_total"]:
                    best[how] = r
        c, g = best["cpu"], best["ocl"]
        err = max(abs(a - b) / abs(a) for a, b in zip(c["buckling_factors"], g["buckling_factors"]))
        for how, r in best.items():
            tail = f"{c['t_total'] / g['t_total']:4.1f}x {err:8.1e}" if how == "ocl" else ""
            print(f"{cname:11s} {r['n_dof']:7d} {how} {r['t_total']:7.3f} {r['t_setup']:6.3f} {r['t_preload']:6.3f} {r['t_kg_build']:5.3f} "
                  f"{r['t_coarse_eig']:6.3f} {r['t_fine_eig']:6.3f} {r['preload_iters']:3d}/{r['coarse_iters']}/{r['fine_iters']:<3d} {tail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="col_40k,col_100k,col_200k,plate_200k")
    ap.add_argument("--nev", type=int, default=0, help="Override mode count (0 = case default)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ccx-threads", type=int, default=0, help="Threads for MKL CCX (0 = default/all)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--buckle-tol", type=float, default=1e-6)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--no-mkl", action="store_true")
    ap.add_argument("--no-spooles", action="store_true")
    ap.add_argument("--rebuild-decks", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    if args.gpu:
        cases = []
        for cname in case_names:
            *geo, def_nev = CASES[cname]
            nev = args.nev or def_nev
            deck_path = os.path.join(CACHE_DIR, f"{cname}_nev{nev}.inp")
            if args.rebuild_decks or not os.path.exists(deck_path):
                build_deck(deck_path, *geo, nev)
            cases.append((cname, deck_path))
        return compare_gpu(cases, args)
    print(f"fastsolve: {EXE}")
    if not args.no_mkl:
        print(f"MKL CCX  : {CCX_MKL} (exists={os.path.exists(CCX_MKL)})")
    if not args.no_spooles:
        print(f"SPOOLES  : {CCX_SPOOLES} (exists={os.path.exists(CCX_SPOOLES)})")
    print()

    header = (
        f"{'case':11s} {'n_dof':>7s} {'fs_tot':>7s} {'read':>5s} {'setup':>6s} {'pre':>6s} "
        f"{'kg':>5s} {'cEig':>6s} {'fEig':>6s} {'p/c/f':>9s} {'rssMB':>6s} "
        f"{'mkl_s':>7s} {'vsMKL':>6s} {'spl_s':>7s} {'vsSPL':>6s} {'eigRel':>9s}"
    )
    print(header)
    print("-" * len(header))

    for cname in case_names:
        nx, ny, nz, Lx, Ly, Lz, fz, def_nev = CASES[cname]
        nev = args.nev if args.nev > 0 else def_nev
        deck_path = os.path.join(CACHE_DIR, f"{cname}_nev{nev}.inp")
        if args.rebuild_decks or not os.path.exists(deck_path):
            build_deck(deck_path, nx, ny, nz, Lx, Ly, Lz, fz, nev)

        fs_res = run_fastsolve(
            deck_path, args.tol, args.buckle_tol,
            threads=args.threads or None, repeats=args.repeats,
        )

        mkl_s, mkl_facs = None, None
        if not args.no_mkl and os.path.exists(CCX_MKL):
            mkl_facs, mkl_s, err = run_ccx(CCX_MKL, deck_path, "mkl", threads=args.ccx_threads or None)
            if err:
                print(f"  [MKL CCX error on {cname}: {err}]", file=sys.stderr)
                mkl_s = None

        spl_s, spl_facs = None, None
        if not args.no_spooles and os.path.exists(CCX_SPOOLES):
            spl_facs, spl_s, err = run_ccx(CCX_SPOOLES, deck_path, "spooles", threads=1)
            if err:
                print(f"  [SPOOLES CCX error on {cname}: {err}]", file=sys.stderr)
                spl_s = None

        ref_facs = mkl_facs or spl_facs
        eig_rel = None
        if ref_facs and len(ref_facs) >= len(fs_res["buckling_factors"]):
            eig_rel = max(
                abs(a - b) / max(abs(b), 1e-30)
                for a, b in zip(fs_res["buckling_factors"], ref_facs)
            )

        fs_tot = fs_res["t_total"]
        it_str = f"{fs_res['preload_iters']}/{fs_res['coarse_iters']}/{fs_res['fine_iters']}"
        mkl_str = f"{mkl_s:7.2f}" if mkl_s else "    n/a"
        vs_mkl = f"{mkl_s / fs_tot:5.1f}x" if mkl_s else "   n/a"
        spl_str = f"{spl_s:7.2f}" if spl_s else "    n/a"
        vs_spl = f"{spl_s / fs_tot:5.1f}x" if spl_s else "   n/a"
        er_str = f"{eig_rel:9.2e}" if eig_rel is not None else "      n/a"

        print(
            f"{cname:11s} {fs_res['n_dof']:7d} {fs_tot:7.3f} {fs_res['t_read']:5.2f} "
            f"{fs_res['t_setup']:6.3f} {fs_res['t_preload']:6.3f} {fs_res['t_kg_build']:5.3f} "
            f"{fs_res['t_coarse_eig']:6.3f} {fs_res['t_fine_eig']:6.3f} {it_str:>9s} "
            f"{fs_res['peak_rss_mb']:6.0f} {mkl_str} {vs_mkl} {spl_str} {vs_spl} {er_str}"
        )


if __name__ == "__main__":
    main()
