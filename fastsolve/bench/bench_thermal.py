"""Multi-scale thermal FEA benchmark suite for fastsolve optimization climb.

Usage:
    python fastsolve/bench/bench_thermal.py [--threads N] [--cases c1,c2] [--save-ref] [--check-ref]
"""
import argparse
import json
import os
import subprocess
import sys

from block import build_block_mesh, fmt_set

HERE = os.path.dirname(os.path.abspath(__file__))
FASTSOLVE_DIR = os.path.abspath(os.path.join(HERE, ".."))
EXE = os.path.join(FASTSOLVE_DIR, "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
CACHE_DIR = os.path.join(FASTSOLVE_DIR, "build", "thermal_bench_decks")
REF_PATH = os.path.join(CACHE_DIR, "ref_baseline.json")

DEFAULT_CASES = [
    "steady_lin_50k",
    "steady_lin_150k",
    "steady_nl_rad_60k",
    "trans_dir_50k",
    "trans_adapt_40k",
    "asm_tie_film_50k",
    "asm_gap_35k",
]


def surf_block(name, flist):
    return f"*SURFACE, NAME={name}, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f in flist)


def face_cards(flist, prefix, tail):
    return "".join(f"{e}, {prefix}{f}, {tail}\n" for e, f in flist)


def make_steady_lin(nx, ny, nz, ortho=False):
    nodes, elems, nid, gx, gy, gz, faces, _, _ = build_block_mesh(nx, ny, nz, 1.5, 0.8, 0.8)
    nx0 = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    mat = "*CONDUCTIVITY, TYPE=ORTHO\n18.0, 45.0, 120.0\n" if ortho else "*CONDUCTIVITY\n55.0\n"
    return (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=NX0\n" + fmt_set(nx0)
        + surf_block("SX1", faces["xmax"])
        + "*MATERIAL, NAME=M1\n" + mat
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 25.0\n"
        + "*DFLUX\nEALL, BF, 8000.0\nSX1, S, 1200.0\n"
        + "*FILM\n" + face_cards(faces["zmax"], "F", "20.0, 35.0")
        + "*END STEP\n"
    )


def make_steady_nl_rad(nx, ny, nz):
    nodes, elems, nid, gx, gy, gz, faces, _, _ = build_block_mesh(nx, ny, nz, 1.2, 0.7, 0.7)
    nx0 = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    return (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=NX0\n" + fmt_set(nx0)
        + "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=-273.15, STEFAN BOLTZMANN=5.670374e-8\n"
        + "*MATERIAL, NAME=INCONEL\n"
        + "*CONDUCTIVITY\n12.0, 0.0\n24.0, 300.0\n38.0, 700.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=INCONEL\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 450.0\n"
        + "*DFLUX\nEALL, BF, 6000.0\n"
        + "*FILM\n" + face_cards(faces["ymax"], "F", "25.0, 18.0")
        + "*RADIATE\n" + face_cards(faces["xmax"], "R", "25.0, 0.85")
        + face_cards(faces["zmax"], "R", "25.0, 0.75")
        + "*END STEP\n"
    )


def make_trans_dir(nx, ny, nz, n_steps=60):
    nodes, elems, nid, gx, gy, gz, faces, n_nodes, _ = build_block_mesh(nx, ny, nz, 1.2, 0.7, 0.7)
    nx0 = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    nall = list(range(1, n_nodes + 1))
    dt = 1.0
    t_end = dt * n_steps
    return (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=NALL\n" + fmt_set(nall)
        + "*NSET, NSET=NX0\n" + fmt_set(nx0)
        + "*MATERIAL, NAME=AL\n"
        + "*CONDUCTIVITY\n160.0\n*DENSITY\n2700.0\n*SPECIFIC HEAT\n900.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=AL\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.0\n"
        + f"*AMPLITUDE, NAME=RAMP\n0.0, 0.1, {t_end * 0.5:.6g}, 1.0, {t_end:.6g}, 1.0\n"
        + f"*STEP, INC={n_steps + 5}\n*HEAT TRANSFER, DIRECT\n{dt}, {t_end}\n"
        + "*BOUNDARY, AMPLITUDE=RAMP\nNX0, 11, 11, 220.0\n"
        + "*DFLUX\nEALL, BF, 5000.0\n"
        + "*FILM\n" + face_cards(faces["xmax"], "F", "20.0, 45.0")
        + "*END STEP\n"
    )


def make_trans_adapt(nx, ny, nz):
    nodes, elems, nid, gx, gy, gz, faces, n_nodes, _ = build_block_mesh(nx, ny, nz, 1.0, 0.6, 0.6)
    nx0 = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    nall = list(range(1, n_nodes + 1))
    return (
        "*NODE\n" + nodes
        + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
        + "*NSET, NSET=NALL\n" + fmt_set(nall)
        + "*NSET, NSET=NX0\n" + fmt_set(nx0)
        + "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=-273.15, STEFAN BOLTZMANN=5.670374e-8\n"
        + "*MATERIAL, NAME=ST\n"
        + "*CONDUCTIVITY\n20.0, 0.0\n45.0, 300.0\n"
        + "*DENSITY\n7800.0\n"
        + "*SPECIFIC HEAT\n450.0, 0.0\n620.0, 300.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=ST\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.0\n"
        + "*STEP, INC=200\n*HEAT TRANSFER, DELTMX=25.0\n15.0, 200.0, 0.1, 40.0\n"
        + "*BOUNDARY\nNX0, 11, 11, 320.0\n"
        + "*FILM\n" + face_cards(faces["xmax"], "F", "20.0, 30.0")
        + "*RADIATE\n" + face_cards(faces["zmax"], "R", "20.0, 0.8")
        + "*END STEP\n"
    )


def make_asm_tie(nx, ny, nz):
    n1, e1, nid1, gx1, gy1, gz1, f1, nn1, ne1 = build_block_mesh(nx, ny, nz, 0.8, 0.6, 0.6, (0.0, 0.0, 0.0), 0, 0)
    n2, e2, nid2, gx2, gy2, gz2, f2, nn2, _ = build_block_mesh(nx, ny, nz, 0.8, 0.6, 0.6, (0.8, 0.0, 0.0), nn1, ne1)
    nx0 = [nid1(0, j, k) for j in range(gy1) for k in range(gz1)]
    return (
        "*NODE\n" + n1 + n2
        + "*ELEMENT, TYPE=C3D10, ELSET=E1\n" + e1
        + "*ELEMENT, TYPE=C3D10, ELSET=E2\n" + e2
        + "*NSET, NSET=NX0\n" + fmt_set(nx0)
        + surf_block("S1R", f1["xmax"])
        + surf_block("S2L", f2["xmin"])
        + "*TIE, NAME=T1, POSITION TOLERANCE=0.02\nS2L, S1R\n"
        + "*MATERIAL, NAME=CU\n*CONDUCTIVITY\n220.0\n*DENSITY\n8900.0\n*SPECIFIC HEAT\n390.0\n"
        + "*MATERIAL, NAME=SS\n*CONDUCTIVITY\n18.0\n*DENSITY\n7900.0\n*SPECIFIC HEAT\n500.0\n"
        + "*SOLID SECTION, ELSET=E1, MATERIAL=CU\n"
        + "*SOLID SECTION, ELSET=E2, MATERIAL=SS\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 180.0\n"
        + "*FILM\n" + face_cards(f2["xmax"], "F", "25.0, 50.0")
        + "*END STEP\n"
        + "*STEP, INC=30\n*HEAT TRANSFER, DIRECT\n2.0, 30.0\n"
        + "*BOUNDARY\nNX0, 11, 11, 300.0\n"
        + "*END STEP\n"
    )


def make_asm_gap(nx, ny, nz):
    n1, e1, nid1, gx1, gy1, gz1, f1, nn1, ne1 = build_block_mesh(nx, ny, nz, 0.7, 0.5, 0.5, (0.0, 0.0, 0.0), 0, 0)
    n2, e2, nid2, gx2, gy2, gz2, f2, nn2, _ = build_block_mesh(nx, ny, nz, 0.7, 0.5, 0.5, (0.7, 0.0, 0.0), nn1, ne1)
    nx0 = [nid1(0, j, k) for j in range(gy1) for k in range(gz1)]
    return (
        "*NODE\n" + n1 + n2
        + "*ELEMENT, TYPE=C3D10, ELSET=E1\n" + e1
        + "*ELEMENT, TYPE=C3D10, ELSET=E2\n" + e2
        + "*NSET, NSET=NX0\n" + fmt_set(nx0)
        + surf_block("S1R", f1["xmax"])
        + surf_block("S2L", f2["xmin"])
        + "*SURFACE INTERACTION, NAME=SI1\n"
        + "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1e6, 1e-3\n"
        + "*GAP CONDUCTANCE\n40.0, 0.0, 0.0\n160.0, 0.0, 250.0\n"
        + "*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\nS2L, S1R\n"
        + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n60.0\n"
        + "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
        + "*SOLID SECTION, ELSET=E2, MATERIAL=M1\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        + "*BOUNDARY\nNX0, 11, 11, 240.0\n"
        + "*FILM\n" + face_cards(f2["xmax"], "F", "20.0, 40.0")
        + "*END STEP\n"
    )


def ensure_decks(cases):
    os.makedirs(CACHE_DIR, exist_ok=True)
    builders = {
        "steady_lin_50k": lambda: make_steady_lin(24, 16, 16, ortho=False),
        "steady_lin_150k": lambda: make_steady_lin(36, 22, 22, ortho=True),
        "steady_nl_rad_60k": lambda: make_steady_nl_rad(26, 17, 16),
        "trans_dir_50k": lambda: make_trans_dir(24, 16, 16, n_steps=60),
        "trans_adapt_40k": lambda: make_trans_adapt(22, 15, 14),
        "asm_tie_film_50k": lambda: make_asm_tie(14, 15, 14),
        "asm_gap_35k": lambda: make_asm_gap(12, 13, 13),
    }
    paths = {}
    for c in cases:
        p = os.path.join(CACHE_DIR, f"{c}.inp")
        if not os.path.exists(p):
            print(f"Generating deck {c}...", flush=True)
            with open(p, "w") as f:
                f.write(builders[c]())
        paths[c] = p
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tol", type=str, default="1e-6")
    ap.add_argument("--cases", type=str, default=None)
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--check-ref", action="store_true")
    ap.add_argument("--ref", type=str, default=REF_PATH)
    args = ap.parse_args()

    cases = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else list(DEFAULT_CASES)
    paths = ensure_decks(cases)
    ref = json.load(open(args.ref)) if (args.check_ref and os.path.exists(args.ref)) else {}
    if args.check_ref and not set(cases) <= set(ref):
        sys.exit(f"--check-ref: no reference in {args.ref} for {', '.join(c for c in cases if c not in ref)}")
    results = {}

    w = max(18, max(len(c) for c in cases) + 1)
    sep = "-" * (w + 106)
    print(f"{'case':<{w}} {'dof':>7} {'inc':>3} {'cb':>2} {'nwt':>3} {'kry':>4} {'rf':>2} "
          f"{'res_ms':>7} {'tan_ms':>7} {'pre_ms':>7} {'kry_ms':>7} {'hfl_ms':>6} {'tot_ms':>8} {'T_min':>8} {'T_max':>8}", flush=True)
    print(sep, flush=True)
    gmean_prod = 1.0
    for name in cases:
        cmd = [EXE, paths[name], "--tol", args.tol, "--threads", str(args.threads)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {name}: {r.stderr}")
            sys.exit(1)
        j = json.loads(r.stdout)
        results[name] = j
        t_solve_all = j["t_setup"] + j["t_solve"] + j["t_hfl"]
        gmean_prod *= max(t_solve_all * 1e3, 1e-3)
        print(f"{name:<{w}} {j['n_dof']:>7d} {j['increments']:>3d} {j['cutbacks']:>2d} {j['newton_iters']:>3d} {j['iters']:>4d} "
              f"{j['precond_builds']+j['precond_refreshes']:>2d} "
              f"{j['t_residual']*1e3:>7.1f} {j['t_tangent']*1e3:>7.1f} {j['t_precond']*1e3:>7.1f} {j['t_krylov']*1e3:>7.1f} "
              f"{j['t_hfl']*1e3:>6.1f} {t_solve_all*1e3:>8.1f} {j['T_min']:>8.3f} {j['T_max']:>8.3f}", flush=True)
        if name in ref:
            scale = max(abs(ref[name]["T_max"] - ref[name]["T_min"]), abs(ref[name]["T_max"]), 1.0)
            rtmin = abs(j["T_min"] - ref[name]["T_min"]) / scale
            rtmax = abs(j["T_max"] - ref[name]["T_max"]) / scale
            rhfl = abs(j["hfl_peak"] - ref[name]["hfl_peak"]) / max(abs(ref[name]["hfl_peak"]), 1e-30)
            if rtmin > 1e-4 or rtmax > 1e-4 or rhfl > 5e-4:
                print(f"  ACCURACY REGRESSION on {name}: dTmin={rtmin:.2e}, dTmax={rtmax:.2e}, dHFL={rhfl:.2e}")
                sys.exit(2)

    score = gmean_prod ** (1.0 / len(cases))
    print(sep)
    print(f"TH_SCORE (geomean t_setup+t_solve+t_hfl, {args.threads} threads): {score:.1f} ms")
    if args.save_ref:
        with open(args.ref, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved reference to {args.ref}")


if __name__ == "__main__":
    main()
