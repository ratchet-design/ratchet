"""Lean multi-scale nonlinear solver benchmark suite for fastsolve optimization climb.

Usage:
    python fastsolve/bench/bench_nl.py [--threads N] [--suite default|extended|all] [--cases c1,c2] [--save-ref] [--check-ref]
"""
import argparse
import json
import math
import os
import subprocess
import sys

from block import build_block_mesh, fmt_set

HERE = os.path.dirname(os.path.abspath(__file__))
FASTSOLVE_DIR = os.path.abspath(os.path.join(HERE, ".."))
EXE = os.path.join(FASTSOLVE_DIR, "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
CACHE_DIR = os.path.join(FASTSOLVE_DIR, "build", "nl_bench_decks")
REF_PATH = os.path.join(CACHE_DIR, "ref_baseline.json")


DEFAULT_CASES = ["cantilever_25k", "cantilever_100k", "follower_30k", "neohookean_40k"]
EXTENDED_CASES = [
    "plastic_25k",
    "tie_30k",
    "contact_sts_25k",
    "contact_fric_20k",
    "transform_spring_25k",
]


def ensure_decks():
    os.makedirs(CACHE_DIR, exist_ok=True)
    paths = {}

    # 1. cantilever_25k: 28x6x6 = 5,040 C3D10, ~25k DOFs, 33% tip deflection (SVK NLGEOM)
    # 2. cantilever_100k: 48x9x9 = 19,440 C3D10, ~98k DOFs, 33% tip deflection (SVK NLGEOM)
    for name, nx, ny, nz in (("cantilever_25k", 28, 6, 6), ("cantilever_100k", 48, 9, 9)):
        p = os.path.join(CACHE_DIR, f"{name}.inp")
        if not os.path.exists(p):
            nodes, elems, nid, gx, gy, gz, _, _, _ = build_block_mesh(nx, ny, nz, 10.0, 1.0, 1.0)
            fix = [nid(0, j, k) for j in range(gy) for k in range(gz)]
            tip = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
            fp = -9.0 / len(tip)
            cloads = "".join(f"{n}, 3, {fp:.12g}\n" for n in tip)
            with open(p, "w") as f:
                f.write("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
                        + "*NSET, NSET=FIX\n" + fmt_set(fix)
                        + "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000.0, 0.3\n"
                        + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
                        + "*BOUNDARY\nFIX, 1, 3\n"
                        + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n"
                        + "*CLOAD\n" + cloads + "*END STEP\n")
        paths[name] = p

    # 3. follower_30k: 32x6x6 = 5,760 C3D10, ~31k DOFs, non-symmetric follower pressure + gravity
    p = os.path.join(CACHE_DIR, "follower_30k.inp")
    if not os.path.exists(p):
        nodes, elems, nid, gx, gy, gz, faces, _, _ = build_block_mesh(32, 6, 6, 8.0, 1.0, 1.0)
        fix = [nid(0, j, k) for j in range(gy) for k in range(gz)]
        dloads = "".join(f"{e}, P{fi}, 1.5\n" for e, fi in faces["zmax"]) + "EALL, GRAV, 9.81, 0, 0, -1\n"
        with open(p, "w") as f:
            f.write("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
                    + "*NSET, NSET=FIX\n" + fmt_set(fix)
                    + "*MATERIAL, NAME=MAT\n*ELASTIC\n6000.0, 0.3\n*DENSITY\n0.2\n"
                    + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
                    + "*BOUNDARY\nFIX, 1, 3\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n"
                    + "*DLOAD\n" + dloads + "*END STEP\n")
    paths["follower_30k"] = p

    # 4. neohookean_40k: 24x8x8 = 7,680 C3D10, ~40k DOFs, 2-material Neo-Hookean + 30% prescribed BC
    p = os.path.join(CACHE_DIR, "neohookean_40k.inp")
    if not os.path.exists(p):
        nodes, elems, nid, gx, gy, gz, _, _, ne = build_block_mesh(24, 8, 8, 4.0, 1.0, 1.0)
        e_left, e_right = range(1, ne // 2 + 1), range(ne // 2 + 1, ne + 1)  # x layers 1-12 and 13-24
        x0 = [nid(0, j, k) for j in range(gy) for k in range(gz)]
        x1 = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
        with open(p, "w") as f:
            f.write("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
                    + "*ELSET, ELSET=ELEFT\n" + fmt_set(e_left)
                    + "*ELSET, ELSET=ERIGHT\n" + fmt_set(e_right)
                    + "*NSET, NSET=X0\n" + fmt_set(x0)
                    + "*NSET, NSET=X1\n" + fmt_set(x1)
                    + "*MATERIAL, NAME=SOFT\n*HYPERELASTIC, NEO HOOKE\n10.0, 0.02\n"
                    + "*MATERIAL, NAME=STIFF\n*HYPERELASTIC, NEO HOOKE\n40.0, 0.005\n"
                    + "*SOLID SECTION, ELSET=ELEFT, MATERIAL=SOFT\n"
                    + "*SOLID SECTION, ELSET=ERIGHT, MATERIAL=STIFF\n"
                    + "*BOUNDARY\nX0, 1, 3\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n"
                    + "*BOUNDARY\nX1, 1, 1, 1.0\nX1, 3, 3, 0.4\n*END STEP\n")
    paths["neohookean_40k"] = p

    # 5. plastic_25k: 28x6x6 C3D10, ~25k DOFs, J2 isotropic hardening NLGEOM + *AMPLITUDE load-unload
    p = os.path.join(CACHE_DIR, "plastic_25k.inp")
    if not os.path.exists(p):
        nodes, elems, nid, gx, gy, gz, _, _, _ = build_block_mesh(28, 6, 6, 10.0, 1.0, 1.0)
        fix = [nid(0, j, k) for j in range(gy) for k in range(gz)]
        tip = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
        fp = -7.5 / len(tip)
        cloads = "".join(f"{n}, 3, {fp:.12g}\n" for n in tip)
        with open(p, "w") as f:
            f.write("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
                    + "*NSET, NSET=FIX\n" + fmt_set(fix)
                    + "*AMPLITUDE, NAME=CYC\n0.0, 0.0, 0.8, 1.0, 1.0, 0.6\n"
                    + "*MATERIAL, NAME=STEEL\n*ELASTIC\n200000.0, 0.3\n"
                    + "*PLASTIC\n250.0, 0.0\n350.0, 0.05\n450.0, 0.2\n"
                    + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
                    + "*BOUNDARY\nFIX, 1, 3\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.2, 1.0, 1e-5, 0.2\n"
                    + "*CLOAD, AMPLITUDE=CYC\n" + cloads + "*END STEP\n")
    paths["plastic_25k"] = p

    # 6. tie_30k: non-matching 2-block C3D10 cantilever joined by *TIE (~30k DOFs, NLGEOM)
    p = os.path.join(CACHE_DIR, "tie_30k.inp")
    if not os.path.exists(p):
        n1, e1, nid1, gx1, gy1, gz1, f1, nn1, ne1 = build_block_mesh(16, 6, 6, 5.0, 1.0, 1.0, (0.0, 0.0, 0.0), 0, 0)
        n2, e2, nid2, gx2, gy2, gz2, f2, _, _ = build_block_mesh(17, 7, 7, 5.0, 1.0, 1.0, (5.0, 0.0, 0.0), nn1, ne1)
        fix = [nid1(0, j, k) for j in range(gy1) for k in range(gz1)]
        tip = [nid2(gx2 - 1, j, k) for j in range(gy2) for k in range(gz2)]
        fp = -9.0 / len(tip)
        cloads = "".join(f"{n}, 3, {fp:.12g}\n" for n in tip)
        smast = "".join(f"{e}, S{fi}\n" for e, fi in f1["xmax"])
        sslav = "".join(f"{e}, S{fi}\n" for e, fi in f2["xmin"])
        with open(p, "w") as f:
            f.write("*NODE\n" + n1 + n2
                    + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1 + e2
                    + "*NSET, NSET=FIX\n" + fmt_set(fix)
                    + "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n" + smast
                    + "*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n" + sslav
                    + "*TIE, NAME=T1, POSITION TOLERANCE=0.05, ADJUST=YES\nSSLAV, SMAST\n"
                    + "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000.0, 0.3\n"
                    + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
                    + "*BOUNDARY\nFIX, 1, 3\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n"
                    + "*CLOAD\n" + cloads + "*END STEP\n")
    paths["tie_30k"] = p

    # 7. contact_sts_25k: non-matching finite-sliding frictionless STS contact (~24k DOFs, NLGEOM)
    p = os.path.join(CACHE_DIR, "contact_sts_25k.inp")
    if not os.path.exists(p):
        n1, e1, nid1, gx1, gy1, gz1, f1, nn1, ne1 = build_block_mesh(14, 7, 5, 4.0, 2.0, 1.0, (0.0, 0.0, 0.0), 0, 0)
        n2, e2, nid2, gx2, gy2, gz2, f2, _, _ = build_block_mesh(15, 8, 5, 3.0, 1.5, 1.0, (0.5, 0.25, 1.0), nn1, ne1)
        bot = [nid1(i, j, 0) for i in range(gx1) for j in range(gy1)]
        top = [nid2(i, j, gz2 - 1) for i in range(gx2) for j in range(gy2)]
        smast = "".join(f"{e}, S{fi}\n" for e, fi in f1["zmax"])
        sslav = "".join(f"{e}, S{fi}\n" for e, fi in f2["zmin"])
        with open(p, "w") as f:
            f.write("*NODE\n" + n1 + n2
                    + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1 + e2
                    + "*NSET, NSET=BOT\n" + fmt_set(bot)
                    + "*NSET, NSET=TOP\n" + fmt_set(top)
                    + "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n" + smast
                    + "*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n" + sslav
                    + "*SURFACE INTERACTION, NAME=SI_LIN\n"
                    + "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n"
                    + "*CONTACT PAIR, INTERACTION=SI_LIN, TYPE=SURFACE TO SURFACE\nSSLAV, SMAST\n"
                    + "*MATERIAL, NAME=MAT\n*ELASTIC\n10000.0, 0.3\n"
                    + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
                    + "*BOUNDARY\nBOT, 1, 3\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n"
                    + "*BOUNDARY\nTOP, 1, 1, 0.25\nTOP, 2, 2, 0.0\nTOP, 3, 3, -0.08\n*END STEP\n")
    paths["contact_sts_25k"] = p

    # 8. contact_fric_20k: frictional STS contact stick-to-slip (~20k DOFs, NLGEOM + *AMPLITUDE)
    p = os.path.join(CACHE_DIR, "contact_fric_20k.inp")
    if not os.path.exists(p):
        n1, e1, nid1, gx1, gy1, gz1, f1, nn1, ne1 = build_block_mesh(13, 6, 5, 4.0, 2.0, 1.0, (0.0, 0.0, 0.0), 0, 0)
        n2, e2, nid2, gx2, gy2, gz2, f2, _, _ = build_block_mesh(14, 7, 5, 3.0, 1.5, 1.0, (0.5, 0.25, 1.0), nn1, ne1)
        bot = [nid1(i, j, 0) for i in range(gx1) for j in range(gy1)]
        top = [nid2(i, j, gz2 - 1) for i in range(gx2) for j in range(gy2)]
        smast = "".join(f"{e}, S{fi}\n" for e, fi in f1["zmax"])
        sslav = "".join(f"{e}, S{fi}\n" for e, fi in f2["zmin"])
        with open(p, "w") as f:
            f.write("*NODE\n" + n1 + n2
                    + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1 + e2
                    + "*NSET, NSET=BOT\n" + fmt_set(bot)
                    + "*NSET, NSET=TOP\n" + fmt_set(top)
                    + "*AMPLITUDE, NAME=PRESS\n0.0, 0.0, 0.4, 1.0, 1.0, 1.0\n"
                    + "*AMPLITUDE, NAME=SHEAR\n0.0, 0.0, 0.4, 0.0, 1.0, 1.0\n"
                    + "*SURFACE, NAME=SMAST, TYPE=ELEMENT\n" + smast
                    + "*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n" + sslav
                    + "*SURFACE INTERACTION, NAME=SI_FRIC\n"
                    + "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.0\n"
                    + "*FRICTION\n0.25, 10000.0\n"
                    + "*CONTACT PAIR, INTERACTION=SI_FRIC, TYPE=SURFACE TO SURFACE\nSSLAV, SMAST\n"
                    + "*MATERIAL, NAME=MAT\n*ELASTIC\n10000.0, 0.3\n"
                    + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
                    + "*BOUNDARY\nBOT, 1, 3\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.2, 1.0, 1e-5, 0.2\n"
                    + "*BOUNDARY\nTOP, 2, 2, 0.0\n"
                    + "*BOUNDARY, AMPLITUDE=PRESS\nTOP, 3, 3, -0.08\n"
                    + "*BOUNDARY, AMPLITUDE=SHEAR\nTOP, 1, 1, 0.15\n*END STEP\n")
    paths["contact_fric_20k"] = p

    # 9. transform_spring_25k: *TRANSFORM (R+C) + *SPRING (nl SPRING1 + SPRINGA) + NLGEOM->PERTURBATION (~24k DOFs)
    p = os.path.join(CACHE_DIR, "transform_spring_25k.inp")
    if not os.path.exists(p):
        nodes, elems, nid, gx, gy, gz, _, _, ne = build_block_mesh(26, 6, 6, 10.0, 1.0, 1.0)
        fix = [nid(0, j, k) for j in range(gy) for k in range(gz)]
        mid_c = [nid(gx // 2, j, k) for j in range(gy) for k in range(gz)]
        tip = [nid(gx - 1, j, k) for j in range(gy) for k in range(gz)]
        sp1_lines = []
        spa_lines = []
        eid = ne
        for n in tip:
            eid += 1
            sp1_lines.append(f"{eid}, {n}\n")
        for j in range(gy):
            eid += 1
            spa_lines.append(f"{eid}, {nid(gx // 2, j, gz - 1)}, {nid(gx - 1, j, gz - 1)}\n")
        fp = -9.0 / len(tip)
        cloads1 = "".join(f"{n}, 3, {fp:.12g}\n" for n in tip)
        fp2 = 1.0 / len(tip)
        cloads2 = "".join(f"{n}, 1, {fp2:.12g}\n" for n in tip)
        s2 = math.sqrt(0.5)
        with open(p, "w") as f:
            f.write("*NODE\n" + nodes
                    + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
                    + "*ELEMENT, TYPE=SPRING1, ELSET=ES1\n" + "".join(sp1_lines)
                    + "*ELEMENT, TYPE=SPRINGA, ELSET=ESA\n" + "".join(spa_lines)
                    + "*NSET, NSET=FIX\n" + fmt_set(fix)
                    + "*NSET, NSET=MIDC\n" + fmt_set(mid_c)
                    + "*NSET, NSET=TIPR\n" + fmt_set(tip)
                    + f"*TRANSFORM, NSET=TIPR, TYPE=R\n1.0, 0.0, 0.0, 0.0, {s2:.15g}, {s2:.15g}\n"
                    + "*TRANSFORM, NSET=MIDC, TYPE=C\n0.0, -5.0, 0.0, 0.0, -5.0, 1.0\n"
                    + "*SPRING, ELSET=ES1, NONLINEAR\n3\n-0.12, -4.0\n-0.012, -1.0\n0.0, 0.0\n0.012, 1.0\n0.12, 4.0\n"
                    + "*SPRING, ELSET=ESA\n\n0.4\n"
                    + "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000.0, 0.3\n"
                    + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
                    + "*BOUNDARY\nFIX, 1, 3\nTIPR, 2, 2, 0.0\n"
                    + "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n"
                    + "*CLOAD\n" + cloads1 + "*END STEP\n"
                    + "*STEP, PERTURBATION\n*STATIC\n"
                    + "*CLOAD, OP=NEW\n" + cloads2 + "*END STEP\n")
    paths["transform_spring_25k"] = p

    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tol", type=str, default="1e-6")
    ap.add_argument("--suite", choices=["default", "extended", "all"], default="default")
    ap.add_argument("--cases", type=str, default=None)
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--check-ref", action="store_true")
    ap.add_argument("--ref", type=str, default=REF_PATH)
    args = ap.parse_args()

    paths = ensure_decks()
    if args.cases is not None:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    elif args.suite == "extended":
        cases = list(EXTENDED_CASES)
    elif args.suite == "all":
        cases = list(DEFAULT_CASES) + list(EXTENDED_CASES)
    else:
        cases = list(DEFAULT_CASES)
    ref = json.load(open(args.ref)) if (args.check_ref and os.path.exists(args.ref)) else {}
    if args.check_ref and not set(cases) <= set(ref):
        sys.exit(f"--check-ref: no reference in {args.ref} for {', '.join(c for c in cases if c not in ref)}")
    results = {}

    w = max(16, max(len(c) for c in cases) + 1)
    sep = "-" * (w + 100)
    print(f"{'case':<{w}} {'dof':>7} {'inc':>3} {'cb':>2} {'nwt':>3} {'kry':>4} {'rf':>2} "
          f"{'res_ms':>7} {'tan_ms':>7} {'pre_ms':>7} {'kry_ms':>7} {'tot_ms':>8} {'u_max':>9} {'vm_pk':>9}", flush=True)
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
        t_solve_all = j["t_setup"] + j["t_solve"]
        gmean_prod *= max(t_solve_all * 1e3, 1e-3)
        print(f"{name:<{w}} {j['n_dof']:>7d} {j['increments']:>3d} {j['cutbacks']:>2d} {j['newton_iters']:>3d} {j['iters']:>4d} "
              f"{j['precond_refreshes']:>2d} "
              f"{j['t_residual']*1e3:>7.1f} {j['t_tangent']*1e3:>7.1f} {j['t_precond']*1e3:>7.1f} {j['t_krylov']*1e3:>7.1f} "
              f"{t_solve_all*1e3:>8.1f} {j['u_max'][0]:>9.5f} {j['vm_peak']:>9.3f}", flush=True)
        if name in ref:
            ru = abs(j["u_max"][0] - ref[name]["u_max"][0]) / max(abs(ref[name]["u_max"][0]), 1e-30)
            rv = abs(j["vm_peak"] - ref[name]["vm_peak"]) / max(abs(ref[name]["vm_peak"]), 1e-30)
            if ru > 1e-4 or rv > 5e-4:
                print(f"  ACCURACY REGRESSION on {name}: u_diff={ru:.2e}, vm_diff={rv:.2e}")
                sys.exit(2)

    score = gmean_prod ** (1.0 / len(cases))
    print(sep)
    label = "NL_SCORE" if cases == DEFAULT_CASES else f"NL_SCORE[{args.suite}]"
    print(f"{label} (geomean t_setup+t_solve, {args.threads} threads): {score:.1f} ms")
    if args.save_ref:
        with open(args.ref, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved reference to {args.ref}")


if __name__ == "__main__":
    main()
