"""Raw results of a finished run for other programs, written to export/raw/ (CONTRACT.md "Raw results").
Usage: python rawout.py <part_dir>   Exit: 0 ok, 5 there is no result to write.
<part>.inp = the solver input file, whole (mesh included); <part>.vtu = mesh and fields of every load case, for ParaView; probes.csv, forces.csv, cases.csv."""
import base64, csv, json, os, re, sys, zlib
from pathlib import Path
import numpy as np
import combine, contract, nonlinear, solvers, strength, thermal, vibration, viz

DIR, NAMES = "export/raw", ("probes.csv", "forces.csv", "cases.csv", "README.txt")
class NoResult(Exception): pass


def forget(pd):  # a new run is not described by the files of the last one; only what write() makes is removed
    d = Path(pd) / DIR
    for f in [*(d / n for n in NAMES), *d.glob("*.inp"), *d.glob("*.vtu")]: f.unlink(missing_ok=True)
    try: d.rmdir()
    except OSError: pass


def deck(fea):  # job.inp with its *INCLUDE files put in place; a file that includes itself (directly or further down) is refused, not followed forever
    def text(p, up=()):
        key = os.path.normcase(os.path.abspath(p))
        if key in up: raise ValueError(f"the deck includes {p.name} in a loop")
        if len(up) >= 32: raise ValueError("the deck nests *INCLUDE more than 32 deep")
        return re.sub(r"(?mi)^\*INCLUDE,\s*INPUT=(.+)$", lambda m: text(p.parent / m.group(1).strip().strip('"'), (*up, key)).rstrip("\n"), p.read_text(encoding="utf-8"))
    return text(fea / "job.inp")


def _array(name, a, comps=()):  # one <DataArray>, zlib-packed
    a = np.ascontiguousarray(a); raw = a.tobytes(); z = zlib.compress(raw, 1); b = lambda x: base64.b64encode(x).decode()
    kind = {"f4": "Float32", "i4": "Int32", "u1": "UInt8"}[a.dtype.str[1:]]; q = name.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
    n = (f' NumberOfComponents="{a.shape[1]}"' if a.ndim > 1 else "") + "".join(f' ComponentName{i}="{c}"' for i, c in enumerate(comps))
    return f'<DataArray type="{kind}" Name="{q}"{n} format="binary">{b(np.array([1, len(raw), 0, len(z)], '<u8').tobytes())}{b(z)}</DataArray>'


VTK_SOLID, VTK_SHELL = {4: 10, 10: 24, 8: 12, 20: 25, 6: 13, 15: 26}, {3: 5, 6: 22, 4: 9, 8: 23}  # nodes per element -> VTK cell type (tet, hex, wedge / tri, quad)


def vtu(path, xyz, conn, points, cells, shell=False):  # conn: rows of one element kind in deck order, which is VTK's order too; points and cells: {name: array or (array, component names)}
    arr = lambda D: "\n".join(_array(k, *(v if isinstance(v, tuple) else (v,))) for k, v in D.items()); n, k = conn.shape
    kind = (VTK_SHELL if shell else VTK_SOLID).get(k)
    if kind is None: raise ValueError(f"no VTK cell for a {'shell' if shell else 'solid'} element of {k} nodes")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64" compressor="vtkZLibDataCompressor">\n'
                f'<UnstructuredGrid><Piece NumberOfPoints="{len(xyz)}" NumberOfCells="{n}">\n<PointData>\n{arr(points)}\n</PointData>\n<CellData>\n{arr(cells)}\n</CellData>\n'
                f'<Points>{_array("Points", xyz.astype(np.float64).astype(np.float32))}</Points>\n<Cells>{_array("connectivity", conn.astype(np.int32).ravel())}{_array("offsets", np.arange(k, n * k + 1, k, np.int32))}'
                f'{_array("types", np.full(n, kind, np.uint8))}</Cells>\n</Piece></UnstructuredGrid></VTKFile>\n')


def fields(su, fea, used, xyz, conn=None):  # {name: array} at the nodes `used`
    an = su.get("analysis", "static"); heat = an in thermal.ANALYSES; sh = (used, xyz, strength.side(su, xyz, np.searchsorted(used, conn))) if su.get("shell") else None
    def at(b, k):  # the rows of the nodes `used`, by exact id; a node the block does not have reads NaN, never its neighbour's value
        if not len(b): return np.full((len(used), k), np.nan, np.float32)
        b = b[np.argsort(b[:, 0])]; j = np.minimum(np.searchsorted(b[:, 0], used), len(b) - 1); hit = b[j, 0] == used
        return np.where(hit[:, None], b[j, 1:1 + k], np.nan).astype(np.float32)
    o, vm = {}, []; six = ("XX", "YY", "ZZ", "XY", "YZ", "XZ")
    if an in vibration.KINDS:  # the response the pictures show; the values at every frequency are not kept
        for v in vibration.read_views(str(fea)):
            ok = np.isin(used, v["ids"]); row = np.searchsorted(v["ids"], used[ok])
            for k, q in (("u", "displacement mm"), ("mises", "von Mises MPa"), ("amag", "acceleration g")): x = np.zeros((len(used), *v[k].shape[1:]), np.float32); x[ok] = v[k][row]; o[f"{q} [{v['label']}]"] = (x, "xyz") if x.ndim > 1 else x
    ex = fea / "excluded.json"; left = {"left out of the verdict": np.isin(used, json.loads(ex.read_text(encoding="utf-8"))).astype(np.uint8)} if ex.is_file() else {}
    if an == "buckle" or an in vibration.MODAL:  # mode shapes at the solver's own scale, without the static step of a buckling run before them
        B, val = solvers.result_blocks(str(fea), sh, values=True); D = B.get("DISP", []); n = su.get("modes" if an != "buckle" else "buckle")
        D = [u for u, _ in solvers.buckle_modes(str(fea), su, D, val)] if an == "buckle" else D[-n:]
        for i, s in enumerate(vibration.load_steps(su)[0] if an != "buckle" else []):  # the preload the part shakes about: the response above is the swing alone
            u, t = at(B["DISP"][i], 3), at(B["STRESS"][i], 6); o.update({f"displacement mm [{s['name']}]": (u, "xyz"), f"stress MPa [{s['name']}]": (t, six), f"von Mises MPa [{s['name']}]": viz.mises(t).astype(np.float32)})
        return {**o, **left, **{f"mode shape [{i}]": (at(d, 3), "xyz") for i, d in enumerate(D, 1)}}
    B = solvers.result_blocks(str(fea), sh, setup=su); timed = thermal.times(su); names = thermal.frame_names(su) if heat or timed else combine.names(su)
    if timed: B = nonlinear.shown_blocks(str(fea), B, len(names))
    if heat and len(B.get("NDTEMP", [])) == len(names) + 1: B = {k: v[1:] for k, v in B.items()}  # the step that only sets the start temperature (thermal.job)
    label = lambda q, n: f"{q} [{n}]" if len(names) > 1 or su.get("steps") else q
    for i, n in enumerate(names or ["static"]):
        T, F, D, S = (B[k][i] if i < len(B.get(k) or ()) else None for k in ("NDTEMP", "FLUX", "DISP", "STRESS"))  # a case the file has no frame for is left out
        if T is not None: o[label("temperature C", n)] = at(T, 1)[:, 0]
        if F is not None: o[label("heat flux W/m2", n)] = (at(F, 3) * 1000, "xyz")
        if D is not None: o[label("displacement mm", n)] = (at(D, 3), "xyz")
        if S is not None: s = at(S, 6); vm.append(viz.mises(s).astype(np.float32)); o[label("stress MPa", n)] = (s, six); o[label("von Mises MPa", n)] = vm[-1]
    if len(vm) > 1: o["von Mises MPa, worst case"] = np.max(vm, axis=0); o["worst case number"] = (np.array(vm) >= (1 - contract.TIE) * np.max(vm, axis=0)).argmax(0).astype(np.int32) + 1
    return {**o, **left}


def own_mesh(pd, R):
    """viz.read_inp of the fine mesh and the nodes its elements use, when the mesh and the solver files on disk are those of the result R (results.json); else NoResult.
    A stopped or failed run leaves its own files beside the last result. So does going back to an older check, which writes results.json anew: the drawing file keeps the time of its result."""
    fea, mesh = pd / "fea" / "fine", pd / "mesh" / "part-fine.inp"; res = next((f for f in (fea / solvers.RESULT, fea / solvers.FRD) if f.is_file()), None)
    if not res or not mesh.is_file(): raise NoResult("the solver files of the last run are not there any more: run the analysis again")
    made = min(f.stat().st_mtime_ns for f in (pd / "results.json", pd / "viz" / "fine.json") if f.is_file())
    if max(res.stat().st_mtime_ns, mesh.stat().st_mtime_ns) > made: raise NoResult("a newer run was solved but did not reach a result, so the solver files do not belong to results.json: run the analysis again")
    m = viz.read_inp(str(mesh)); used = np.unique(m[2])
    if len(used) != ((R.get("levels") or {}).get("fine") or {}).get("nodes"): raise NoResult("the mesh on disk is not the one of results.json: run the analysis again")
    return m, used


def solved_setup(pd):
    """The setup the result was solved with: the page may have changed setup.json since. NoResult when it is not there any more."""
    import events
    f, now = pd / "results.json", pd / "setup.json"
    if (S := events.solved(pd, f)) is not None: return S
    if not now.is_file() or now.stat().st_mtime_ns > f.stat().st_mtime_ns: raise NoResult("the setup was changed after the last result and the one it was solved with is not there any more: run the analysis again")
    return json.loads(now.read_text(encoding="utf-8"))


def write(pd):  # the files written, as paths; raises NoResult with one sentence
    pd = Path(pd); fea, jr = pd / "fea" / "fine", pd / "results.json"
    try: R = json.loads(jr.read_text(encoding="utf-8"))
    except (OSError, ValueError): raise NoResult("this part has no finished result yet")
    if R.get("analysis") == "frame": raise NoResult("a tube frame is solved without a mesh and a solver input file: its numbers are all in results.json")
    if not (fea / "job.inp").is_file(): raise NoResult("the solver files of the last run are not there any more: run the analysis again")
    (ids, X, conn, bodies), used = own_mesh(pd, R); su = solved_setup(pd); xyz = X[np.argsort(ids)][np.searchsorted(np.sort(ids), used)]
    forget(pd); d = pd / DIR; d.mkdir(parents=True, exist_ok=True); stem = pd.name; an, L = R.get("analysis", "static"), R["levels"]; fi, co = L["fine"], L.get("coarse") or {}; static = an in ("static", *thermal.ANALYSES); names = thermal.frame_names(su) if an in thermal.ANALYSES else combine.names(su)
    bs = fea / "buckle_scale.json"; scale = json.loads(bs.read_text(encoding="utf-8"))["scale"] if an == "buckle" and bs.is_file() else None
    head = ["Solver input file of the fine mesh. Units mm, N, MPa, t.", *(["Load combinations are not in here: they are added up from the steps (cases.csv)."] if combine.of(su) else []), *(["The solver works out the natural frequencies and mode shapes; the response is added up from them afterwards."] if an in vibration.KINDS else []), *([f"The loads are written x {scale:g}: multiply the buckling factors of the solver by {scale:g}."] if scale else [])]
    (d / f"{stem}.inp").write_text("".join(f"** {h}\n" for h in head) + deck(fea), encoding="utf-8", newline="\n")
    body = np.zeros(len(conn), np.int32)
    for i, (_, a, b) in enumerate(bodies): body[a - 1:b] = i
    vtu(d / f"{stem}.vtu", xyz, np.searchsorted(used, conn), {"node": used.astype(np.int32), **fields(su, fea, used, xyz, conn)}, {"element": np.arange(1, len(conn) + 1, dtype=np.int32), "body": body}, shell=bool(su.get("shell")))
    def table(name, rows):
        with open(d / name, "w", encoding="utf-8", newline="") as f: csv.writer(f).writerows(rows)
    P, case = su.get("probes") or {}, lambda lv: lv.get("steps") or {(names[0] if an in thermal.ANALYSES and len(names) == 1 else "static" if an == "static" else an): lv.get("probes") or {}}
    pct = lambda a, b: 100 * (b / a - 1) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a else ""
    unit = lambda n: {"U": "mm", "S": "MPa", "A": "g", "T": "C", "HFL": "W/m2", "F": "Hz", "BF": "load factor"}.get((P.get(n) or {}).get("field") or ("F" if an in vibration.MODAL else "BF" if an == "buckle" else ""), "")
    table("probes.csv", [["probe", "case", "unit", "coarse", "fine", "change_pct"], *([n, c, unit(n), a := (case(co).get(c) or {}).get(n, ""), v, "" if unit(n) == "C" else pct(a, v)] for c, vs in case(fi).items() for n, v in vs.items())])
    row = lambda r, k: [*(r.get(k) or [""] * 3)]
    F = [[s, "support", c, *row(r, "force"), *row(r, "moment"), *row(r, "at"), "", ""] for s, cs in (fi.get("reactions") or {}).items() for c, r in cs.items()]
    F += [[s, "connection or coupling", c, *row(r, "force"), *row(r, "moment"), *row(r, "at"), r.get("normal_N", ""), r.get("shear_N", "")] for s, cs in (fi.get("connections") or {}).items() for c, r in cs.items() if isinstance(r, dict)]
    if F: table("forces.csv", [["name", "kind", "case", "Fx_N", "Fy_N", "Fz_N", "Mx_Nmm", "My_Nmm", "Mz_Nmm", "at_x_mm", "at_y_mm", "at_z_mm", "normal_N", "shear_N"], *F])
    if static:
        made, st, eq = {c["name"]: combine.text(c) for c in combine.of(su)}, fi.get("stress_steps") or {}, fi.get("equilibrium") or {}
        table("cases.csv", [["number", "case", "made_of", "verdict_stress_MPa", "applied_Fx_N", "applied_Fy_N", "applied_Fz_N"],
                            *([i, c, made.get(c, "solved"), st.get(c, fi.get("stress", "") if len(case(fi)) == 1 else ""), *((eq.get(c) or {}).get("applied_force") or [""] * 3)] for i, c in enumerate(names or ["static"], 1))])
    what = {".inp": "solver input file, mesh included (Abaqus / CalculiX syntax)", ".vtu": "mesh and results of every load case, opens in ParaView" + ("; 'worst case number' counts as in cases.csv" if static and an != "thermal" and len(names) > 1 else ""), "probes.csv": "every probe in every case, coarse and fine mesh; no change in percent for a temperature, results.json has it",
            "forces.csv": "force and moment of every support (about the point at_x, at_y, at_z), and of every connection and coupling", "cases.csv": "the load cases or result times, and what the combinations are made of"}
    files = sorted(p for p in d.iterdir() if p.name != "README.txt")
    (d / "README.txt").write_text(f"Raw results of {stem} ({an}, {fi['nodes']} nodes, solved with {(fi.get('solver') or {}).get('name', '')}). Units mm, N, MPa.\n\n" + "".join(f"{p.name}: {what.get(p.name) or what[p.suffix]}\n" for p in files)
                                  + ("\nBodies in the .vtu: " + ", ".join(f"{i} = {n}" for i, (n, *_) in enumerate(bodies)) + "\n" if len(bodies) > 1 else ""), encoding="utf-8", newline="\n")
    return [*files, d / "README.txt"]


if __name__ == "__main__":
    try: out = write(sys.argv[1])
    except NoResult as e: print(f"ERROR: {e}"); sys.exit(5)
    for p in out: print(f"[raw] {p.relative_to(sys.argv[1]).as_posix()} ({p.stat().st_size} bytes)")
