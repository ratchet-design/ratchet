"""Topology optimisation: compliance minimisation at a target volume fraction. SiMPL (simpl() below) when an external solver solves the series, else BESO (soft kill, Huang and Xie 2010).
cad/part.py is the design domain; setup.json "topology": {volume_fraction, keep, filter_mm, er, max_iter, penalty, xmin, method: simpl|beso, cycles, coarse_start}.
cycles (SiMPL, default 1, with a coarse start 2): solver iterations per design step from the solution before, 0 = every step converged.
coarse_start (SiMPL, default false): the search starts from the layout of a mesh with elements START times larger.
Usage: python topo.py <part_dir> [check]   Exit: 0 converged, 1 stopped at max_iter, 2 tool failure, 5 invalid topology block / setup / max_iter too low.
check: validate the topology block and max_iter only (no optimisation, nothing logged): exit 0 when max_iter >= the minimum this layout needs, else 5 with the minimum on stdout."""
import math, sys, os, re, json, shutil, subprocess, time, traceback
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
import viz
import arrays, contract
import solvers

CCX = contract.ccx_exe()  # same lookup as engine.py: RATCHET_CCX, else the user's own MKL build, else ccx on PATH
THREADS = contract.cores()
FULL_AFTER = .15  # while the volume shrinks, each time about this much of the removable volume has gone the iteration is solved on the full elements and corrects those on the corner nodes: without it a layout came out 3.4 % softer

if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # user names reach a redirected stdout: UTF-8 whatever the Windows code page
P = os.path.abspath(sys.argv[1])
CHECK =len(sys.argv) > 2 and sys.argv[2] == "check"
HERE = os.path.dirname(os.path.abspath(__file__))
def path(*a): return os.path.join(P, *a)
def jwrite(p, d, **kw):  # whole or not at all: a reader never sees half a file, and the handle is closed
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f: json.dump(d, f, **kw)
    os.replace(tmp, p)
def log(msg):
    if not CHECK: contract.log_line(path("log.jsonl"), "topology", msg)
    print(f"[topology] {msg}", flush=True)
def die(code, msg): log(msg); sys.exit(code)

def read_sets(p):  # every *NSET of the mesh file: {name: node ids}
    txt = open(p, encoding="utf-8").read()
    return {m.group(1): np.array([int(t) for t in re.split(r"[,\s]+", m.group(2).strip()) if t]) for m in re.finditer(r"^\*NSET, NSET=([^\n,]+)\n(.*?)(?=^\*|\Z)", txt, re.S | re.M)}

def read_else(p, steps, used):  # job.dat: blocks headed "internal energy (element, energy) ..." -> (steps, n) array, row = element id - 1; used: the elements of the deck, the others hold no energy
    out, blk = [], None
    for l in open(p, encoding="utf-8"):
        if "internal energy" in l: blk = np.where(used, np.nan, 0.0); out.append(blk)
        elif blk is not None and (x := l.split()) and len(x) == 2 and x[0].isdigit(): blk[int(x[0]) - 1] = float(x[1])
    if len(out) != steps or any(np.isnan(b).any() for b in out): die(2, f"job.dat has {len(out)} ELSE block(s) for {steps} step(s) (or missing elements); see fea/topo/ccx.log")
    return np.array(out)

class Decks:
    """CalculiX's deck of one iteration, fea/topo/job.inp. Nearly all the time of an iteration goes into the factorisation, so its matrix is kept small: void
    elements that touch no solid one are left out, and while the volume still shrinks most iterations keep the corner nodes of the elements only (C3D4). A model with a card outside
    CARDS keeps the whole mesh, as does an iteration whose solid would fall into pieces. keep_all: the void stays in; with an extrude direction leaving it out gains nothing,
    the layout then takes more iterations to settle."""
    CARDS = {"*INCLUDE", "*MATERIAL", "*ELASTIC", "*DENSITY", "*SOLID SECTION", "*BOUNDARY", "*RIGID BODY", "*TRANSFORM", "*CLOAD", "*DLOAD", "*STEP", "*STATIC", "*NODE FILE", "*EL FILE", "*NODE PRINT", "*END STEP"}

    def __init__(self, base, ids, tets, void, nu, keep_all):
        self.base, self.tets, self.void, self.keep_all, n = {10: base}, tets, void, keep_all, len(tets); self.steps = sum(l.startswith("*STEP") for l in base)
        txt = open(path("mesh", "part-coarse.inp"), encoding="utf-8").read(); a = txt.index("*ELEMENT, TYPE=C3D10"); b = txt.find("\n*", a) + 1 or len(txt)
        self.whole = "*ELEMENT" in txt[b:] or "*ELSET" in txt[b:] or not {l.split(",")[0].strip().upper() for l in base if re.match(r"\*[^*]", l)} <= self.CARDS
        if self.whole: return
        self.mesh = {10: (txt[:a], txt[b:])}; low = self.corners(txt[:a], txt[b:], base) if nu <= 0.4 else None  # C3D4 locks in a material that hardly changes its volume
        if low: self.mesh[4], self.base[4] = low[:2], low[2]
        for k, (nodes, sets) in self.mesh.items():
            for f, t in ((f"nodes{k}.inp", nodes), (f"sets{k}.inp", sets)): open(path("fea", "topo", f), "w", encoding="utf-8").write(t)
        self.rows = {k: [t % tuple(r) for r in np.column_stack([np.arange(1, n + 1), tets[:, :k]]).tolist()] for k, t in ((4, "%d, %d, %d, %d, %d"), (10, "%d, %d, %d, %d, %d, %d, %d, %d, %d,\n%d, %d")) if k in self.mesh}
        F = np.sort(np.concatenate([tets[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]), axis=1); o = np.lexsort(F.T); F = F[o]; two = (F[1:] == F[:-1]).all(1)
        self.next = o[:-1][two] % n, o[1:][two] % n  # the pairs of elements that share a face
        self.at = coo_matrix((np.ones(4 * n), (np.repeat(np.arange(n), 4), np.searchsorted(ids, tets[:, :4]).ravel())), shape=(n, len(ids))).tocsr(); self.of = self.at.T.tocsr()

    def corners(self, nodes, sets, base):  # (nodes, sets, deck lines) of the mesh without its midside nodes, or None when a support or load would be lost
        ends = {}  # midside node: the two corners it lies between
        for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)), 4): ends.update(zip(self.tets[:, k].tolist(), self.tets[:, [i, j]].tolist()))
        keep, S = [], []
        for m in re.finditer(r"(\*NSET, NSET=([^\n,]+)\n)(.*?)(?=^\*|\Z)", sets, re.S | re.M):
            a = [int(t) for t in re.split(r"[,\s]+", m[3].strip()) if t]; c = [i for i in a if i not in ends]
            if len(c) < min(3, len(a)): return None  # a support on one midside node, say
            keep += [m[2]] * (len(c) < len(a)); S.append(m[1] + "".join(", ".join(map(str, c[i:i + 8])) + ",\n" for i in range(0, len(c), 8)))
        out, card = [], ""
        for l in base:
            if l.startswith("*"): card = l.split(",")[0].strip().upper(); out.append(l); continue
            f = [t.strip() for t in l.split(",")]; mid = f[0].isdigit() and int(f[0]) in ends
            if card == "*CLOAD" and f[0] in keep or card == "*BOUNDARY" and mid: return None
            out += [f"{c}, {f[1]}, {float(f[2]) / 2:.12g}" for c in ends[int(f[0])]] if card == "*CLOAD" and mid else [l]  # half to each end, as for an even load on the edge or face
        return "".join(l for l in nodes.splitlines(True) if not (f := l.split(",")[0]).isdigit() or int(f) not in ends), "".join(S), out

    def write(self, x, corner, moves):  # corner: corner nodes only, where the model allows it; moves: the displacements too -> (the elements in the deck, its number of nodes)
        solid = x > .5; use, k = np.ones(len(x), bool), 4 if corner and 4 in self.base else 10
        if not self.whole and not self.keep_all:
            near = self.at @ (self.of @ solid.astype(float)) > 0; i, j = self.next; m = near[i] & near[j]; at = np.cumsum(near) - 1
            if connected_components(coo_matrix((np.ones(m.sum()), (at[i[m]], at[j[m]])), shape=(near.sum(),) * 2), directed=False)[0] == 1: use = near
        parts = [(nm, np.nonzero(sel)[0], mt) for nm, sel, mt in (("SOLID", solid, "MAT"), ("VOID", ~solid & use, "VOID")) if sel.any()]
        des = ["*MATERIAL, NAME=VOID", "*ELASTIC", self.void]
        for nm, e, _ in parts:
            if self.whole: des += [f"*ELSET, ELSET={nm}"] + [", ".join(map(str, e[i:i + 16] + 1)) for i in range(0, len(e), 16)]
            else: des += [f"*ELEMENT, TYPE=C3D{k}, ELSET={nm}"] + [self.rows[k][i] for i in e]
        if not self.whole: des += ["*ELSET, ELSET=EALL"] + [nm for nm, _, _ in parts]
        body, skip = [], False
        for l in self.base[k]:
            if skip: skip = False; continue
            if l.startswith(("*NODE FILE", "*EL FILE", "*NODE PRINT")): skip = True; continue
            if l.startswith("*INCLUDE"): body += [l, "*INCLUDE, INPUT=design.inp"] if self.whole else [f"*INCLUDE, INPUT={f}.inp" for f in (f"nodes{k}", "design", f"sets{k}")]; continue
            if l.startswith("*SOLID SECTION, ELSET=EALL"): body += [f"*SOLID SECTION, ELSET={nm}, MATERIAL={mt}" for nm, _, mt in parts]; continue
            if l.startswith("*END STEP"): body += ["*EL PRINT, ELSET=EALL", "ELSE"] + (["*NODE FILE", "U"] if moves else [])
            body.append(l)
        for f, t in (("design.inp", des), ("job.inp", body)): open(path("fea", "topo", f), "w", encoding="utf-8").write("\n".join(t) + "\n")
        return use, len(np.unique(self.tets[use, :k]))

def boundary(ids, xyz, tets):  # tet faces used once, outward: (triangles as node ids, normals)
    F = np.concatenate([tets[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]); O = np.concatenate([tets[:, o] for o in (3, 2, 1, 0)])
    ix = arrays.singles(arrays.triples(F, int(F.max(initial=-1)) + 1)); T, O = F[ix], O[ix]; r = lambda a: xyz[np.searchsorted(ids, a)]
    a, b, c, d = r(T[:, 0]), r(T[:, 1]), r(T[:, 2]), r(O)
    fl = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) > 0; T[fl] = T[fl][:, [0, 2, 1]]
    return T

def slab_volumes(h, V, n):  # the volume in each of n equal slabs between the lowest and highest corner; h: (tets, 4) corner heights, V: tet volumes. Every tet is cut exactly at the slab faces: sorting tets by their centres reads 0 in some slabs of a thin prismatic plate
    lo, hi = h.min(), h.max()
    a, b, c, d = (np.sort(h, axis=1) + np.arange(4) * 1e-6 * (hi - lo)).T  # distinct heights, so no division by zero
    def below(t):  # the share of each tet below height t (a tetrahedron cut by a plane, in closed form)
        mid = np.maximum(t - a, 0) ** 3 / ((b - a) * (c - a) * (d - a)) - np.maximum(t - b, 0) ** 3 / ((b - a) * (c - b) * (d - b))
        return np.where(t < c, mid, 1 - np.maximum(d - t, 0) ** 3 / ((d - a) * (d - b) * (d - c)))
    return np.diff([0.0] + [float(V @ below(t)) for t in np.linspace(lo, hi, n + 1)[1:-1]] + [float(V.sum())])


COARSE_START = False  # topology.coarse_start when the setup does not say
START = 3  # the layout search starts on a mesh with elements this many times larger
SIMPL_MIN_IT = 40  # SiMPL: the fewest design steps topology.max_iter may allow (20 before its stop rule may judge, and room to settle)
EMIN, SIMP_PEN = 1e-6, 3.0  # SiMPL: the stiffness of empty material, and the SIMP penalty E(r) = EMIN + (1 - EMIN) r^3

def simpl_ask(it, r, at, cycles):
    """What the solve of design step it asks for (Series.solve keywords; the energies only, no displacements). cycles 0: converged every time. Else
    that many iterations from the last solution, and the solver's kept preconditioner refreshed often enough that it never lags far behind the
    stiffness. A new one (full, the dear refresh) every 25 steps or once r moved 0.35 anywhere since the last; its coarse levels' values (ops)
    every step up to step 10, every 3rd up to step 20, then every 5th or once r moved 0.08; else only the finest level (diag).
    at: {"full": r, "ops": r, "full_it": step, "ops_it": step} at the last of each."""
    if not cycles: return {"displacement": False}
    full = it - at["full_it"] >= 25 or np.abs(r - at["full"]).max() > .35
    ops = it <= 10 or it <= 20 and it - at["ops_it"] >= 3 or it > 20 and (it - at["ops_it"] >= 5 or np.abs(r - at["ops"]).max() > .08)
    refresh = "full" if full else "ops" if ops else "diag"
    if refresh != "diag": at.update(ops=r, ops_it=it, **({"full": r, "full_it": it} if full else {}))
    return {"cycles": cycles, "refresh": refresh, "displacement": False}

def settled(H, loose=False):  # H: the history from step 1 on. Three steps in a row that hardly change the layout and the compliance, and few elements left that are neither solid nor empty
    moved, dC, net = (.02, .01, .015) if loose else (.005, .003, .005); C = [h["compliance"] for h in H[-4:]]
    return (len(C) == 4 and all(h["moved"] < moved for h in H[-3:]) and all(abs(b - a) < dC * b for a, b in zip(C, C[1:]))
            and abs(C[3] - C[0]) < net * C[3] and H[-1]["gray"] < .4)

def simpl(solve, V, kept, Wf, project, project_t, vf, mi, cycles=1, say=print, start=None, draft=False):
    """SiMPL topology optimisation (mirror descent on the logit of the density, Keith and Surowiec 2023): compliance at the volume fraction vf.
    The design x lives on the free elements; the stiffness of an element is E(r), r the design made symmetric (project) and filtered with the
    weights Wf (volume weighted, free elements only); kept elements have r = 1. solve(factors, **simpl_ask) -> element energies (steps,
    elements). Step 0 solves the full domain, converged; with cycles >= 1 every later step takes that many iterations from the solution
    before; the last design is solved converged. start: the density of every element to begin with (else an even one); its first design is solved
    converged too. draft: a layout to start from on a finer mesh: it stops as soon as it hardly changes and has no last solve (energies None).
    Returns (r, energies, history, converged, compliance of the full domain, the design x on every element)."""
    n = len(V); free = np.nonzero(~kept)[0]; Vf = V[free]; WVf = Wf @ Vf; Vt = V.sum(); target = vf * Vt - V[kept].sum()
    def whole(xf): x = np.ones(n); x[free] = xf; return project(x)
    def phys(xf):  # design -> r on every element
        x = whole(xf); r = np.ones(n); r[free] = np.clip((Wf @ (Vf * x[free])) / WVf, 0, 1); return r
    def grad(E, r):  # d compliance / d x per volume: the exact adjoint of the filter and of the projection
        dr = -SIMP_PEN * (1 - EMIN) * r ** (SIMP_PEN - 1) / (EMIN + (1 - EMIN) * r ** SIMP_PEN) * 2 * E.sum(0)
        z = np.zeros(n); z[free] = Vf * (Wf.T @ (dr[free] / WVf)); return project_t(z)[free] / Vf
    z = np.zeros(n); z[free] = Vf * (Wf.T @ (Vf / WVf)); cv = project_t(z)[free]  # the volume of r on the free elements is cv @ x: linear in the design (the filter's rows sum to 1, so r stays in [0, 1])
    def onto_volume(q):  # psi = q + m with the volume of r at the target, m by bisection
        lo, hi = -q.max() - 40, -q.min() + 40
        for _ in range(80):
            m = (lo + hi) / 2
            if cv @ expit(q + m) > target: hi = m
            else: lo = m
        return np.clip(q + (lo + hi) / 2, -40, 40)
    C0 = 2 * solve(np.ones(n), displacement=False, **({"cycles": 0, "tol": 1e-6, "refresh": "full"} if cycles else {})).sum()
    hist, Cs, conv, al = [{"it": 0, "vf": 1.0, "compliance": C0}], [], False, None
    x0 = target / cv.sum(); psi = np.full(len(free), math.log(x0 / (1 - x0)))
    if start is not None: lo = expit(-3); p = np.clip(start[free], lo, 1 - lo); psi = onto_volume(np.log(p / (1 - p)))  # softened to 0.05 .. 0.95: an element that starts fully solid or empty could no longer change sides
    xf = expit(psi); r = phys(xf); at = {"full": r, "ops": r, "full_it": 0, "ops_it": 0}
    for it in range(1, mi):
        r = phys(xf); E = solve(EMIN + (1 - EMIN) * r ** SIMP_PEN, **({"cycles": 0, "tol": 1e-6, "refresh": "full", "displacement": False} if start is not None and it == 1 and cycles else simpl_ask(it, r, at, cycles))); C = 2 * E.sum()
        hist.append({"it": it, "vf": float(V @ r / Vt), "compliance": C}); Cs.append(C)
        if it % 5 == 0: say(f"iter {it}: vf {hist[-1]['vf']:.4f} compliance {C:.6g}")
        g = grad(E, r)
        if al is None: al = 1 / max(np.abs(g).max(), 1e-300)
        else:  # a Barzilai-Borwein step in the mirror (logit) variable, held within 0.2 to 5 times the last one
            dx = xf - xp; al = np.clip(abs(dx @ (Vf * (psi - pp))) / max(abs(dx @ (Vf * (g - gp))), 1e-300), .2 * al, 5 * al)
        xp, pp, gp = xf, psi, g; psi = onto_volume(psi - al * g); xf = expit(psi)
        moved = float(Vf @ np.abs(xf - xp)) / Vf.sum()  # the mean change by volume: a few elements may still flip whole while the layout has settled
        if draft or start is not None:
            hist[-1].update(moved=moved, gray=float(Vf @ (4 * xf * (1 - xf))) / Vf.sum())
            if settled(hist[1:], draft): conv = True; break
        elif len(Cs) >= 20 and moved < .005 and abs(np.mean(Cs[-5:]) - np.mean(Cs[-10:-5])) / np.mean(Cs[-5:]) < 3e-3: conv = True; break
    r = phys(xf); E = None if draft else solve(EMIN + (1 - EMIN) * r ** SIMP_PEN, displacement=True, **({"cycles": 0, "tol": 1e-6, "refresh": "ops"} if cycles else {}))  # with the displacements, for the viewer
    return r, E, hist, conv, C0, whole(xf)


def clear_start():  # the coarser mesh and its files
    shutil.rmtree(path("fea", "start"), ignore_errors=True)
    for f in ("part-start.inp", "surface-start.json"):
        if os.path.exists(path("mesh", f)): os.remove(path("mesh", f))

def main():
    try: S = json.load(open(path("setup.json"), encoding="utf-8"))
    except (OSError, ValueError): die(5, "setup.json missing or not valid JSON")
    T = S.get("topology")
    if not isinstance(T, dict): die(5, "setup.json has no topology block")
    vf = T.get("volume_fraction")
    if not isinstance(vf, (int, float)) or not 0 < vf < 1: die(5, f"topology.volume_fraction must be in (0, 1), got {vf!r}")
    if S.get("analysis", "static") != "static": die(5, "topology needs a static analysis")
    if x := contract.linear_only(S): die(5, x)
    mesh = S.get("mesh", {})
    if not isinstance(mesh, dict): die(5, f"setup.json mesh must be an object, got {mesh!r}")
    ms = mesh.get("size_mm", 0)
    if not isinstance(ms, (int, float)) or isinstance(ms, bool): die(5, f"setup.json mesh.size_mm must be a number, got {ms!r}")
    er, mi, pen, xmin = T.get("er", 0.02), T.get("max_iter", 120), T.get("penalty", 3), T.get("xmin", 0.01)
    rad = T.get("filter_mm", 2 * ms); keep = T.get("keep", [])  # filter 2 x mesh: 3 x gave a 6% less stiff layout on the cantilever benchmark
    cyc = T.get("cyclic"); ext = T.get("extrude"); mir = T.get("mirror")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # a string, null, NaN or inf here is an invalid block (exit 5), not a crash
    if not (all(num(v) for v in (rad, er, mi, pen, xmin)) and rad > 0 and 0 < er < 1 and mi >= 1 and float(mi).is_integer() and pen >= 1 and 0 < xmin < 1): die(5, "topology: need filter_mm > 0, 0 < er < 1, a whole max_iter >= 1, penalty >= 1, 0 < xmin < 1")
    mi = int(mi)
    method, cycles, early = T.get("method"), T.get("cycles"), T.get("coarse_start", COARSE_START)
    if method not in (None, "simpl", "beso"): die(5, f"topology.method must be 'simpl' or 'beso', got {method!r}")
    if not isinstance(early, bool): die(5, f"topology.coarse_start must be true or false, got {early!r}")
    if cycles is not None and not (isinstance(cycles, int) and not isinstance(cycles, bool) and cycles >= 0): die(5, f"topology.cycles must be a whole number >= 0, got {cycles!r}")
    if cyc is not None:
        if not isinstance(cyc, dict) or cyc.get("axis") not in ("x", "y", "z") or not isinstance(cyc.get("n"), int) or cyc["n"] < 2:
            die(5, f"topology.cyclic must be {{axis: x|y|z, n: int>=2, center?: [x,y,z]}}, got {cyc!r}")
    if ext is not None and ext not in ("x", "y", "z"):
        die(5, f"topology.extrude must be 'x', 'y', or 'z', got {ext!r}")
    mirs = ([mir] if isinstance(mir, dict) else list(mir)) if mir is not None else []
    for mp in mirs:
        if not isinstance(mp, dict) or mp.get("axis") not in ("x", "y", "z") or not isinstance(mp.get("at", 0), (int, float)):
            die(5, f"topology.mirror entries must be {{axis: x|y|z, at?: number}}, got {mp!r}")
    if not keep:
        log("WARNING: topology.keep is empty — only BC and load face elements are preserved; add hub/rim/mounting regions to topology.keep")
    if not (CHECK and os.path.exists(path("mesh", "part-coarse.inp"))):  # check reuses the coarse mesh of the static setup (same mesh size, same regions)
        clear_start(); early = early and method != "beso" and solvers.external()[0] is not None
        r = subprocess.Popen([sys.executable, os.path.join(HERE, "engine.py"), P, "coarse", *([f"start={START}"] if early and not CHECK else [])], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        out = []
        for ln in r.stdout:  # the engine's [queue] lines reach this job's log, so job_status and the console read a wait for the engine as queued
            out.append(ln)
            if ln.startswith(contract.QUEUE_MARK): print(ln, end="", flush=True)
        if rc := r.wait(): die(5 if rc == 5 else 2, f"engine coarse failed rc={rc}: " + " | ".join("".join(out).strip().splitlines()[-3:]))

    QT0 = time.time()
    if not CHECK:
        # the engine's queue (engine.py queue()): our ccx loop waits for another part's run to finish
        if not os.environ.get("ENGINE_LOCK_HELD"):  # jobs.py, our parent, holds the lock for this job
            lk = oskit.open_lock()
            if not oskit.try_lock(lk):  # the same [queue] lines as engine.py queue(), so job_status says queued (not running) while it waits
                print(f"{contract.QUEUE_MARK} {contract.QUEUE_WAIT_MSG}", flush=True); oskit.lock(lk); print(f"{contract.QUEUE_MARK} {contract.QUEUE_TURN_MSG}", flush=True)
        QT0 = time.time()  # the run time limit counts from the queue grant, as engine.py T0 does (contract.wait_limited)
    keep_names = [k if isinstance(k, str) else f"KEEP{i}" for i, k in enumerate(keep)]
    def domain(inp, h):  # what a mesh with elements of h mm gives the search: its elements, those that stay solid, and the symmetry of the layout
        ids, xyz, tets, *_ = viz.read_inp(inp); n = len(tets)
        row = lambda a: np.searchsorted(ids, a)
        X4 = xyz[row(tets)]; ctr = X4.mean(1)
        V = np.abs(np.einsum("ij,ij->i", np.cross(X4[:, 1] - X4[:, 0], X4[:, 2] - X4[:, 0]), X4[:, 3] - X4[:, 0])) / 6
        sets = read_sets(inp)
        bc_nodes = [v for nm, v in sets.items() if nm not in keep_names]
        kp_nodes = [v for nm, v in sets.items() if nm in keep_names]
        kept = np.isin(tets, np.unique(np.concatenate(bc_nodes))).any(1) if bc_nodes else np.zeros(n, bool)
        if kp_nodes:  # bulk/face keep regions: >=3 corner nodes inside avoids bloating a coarse boundary by a full element layer
            kept |= np.isin(tets, np.unique(np.concatenate(kp_nodes))).sum(1) >= 3
        tree = cKDTree(ctr)
        # Manufacturing & symmetry projections (cyclic symmetry for rotating parts, mirror planes, 2D plate extrusion)
        cyc_idx, mir_idx, ext_idx = [], [], []
        if cyc is not None:
            ax = "xyz".index(cyc["axis"]); u, w = [i for i in range(3) if i != ax]
            nc = int(cyc["n"]); c0 = np.array(cyc.get("center", [0.0, 0.0, 0.0]), float)
            du, dw = ctr[:, u] - c0[u], ctr[:, w] - c0[w]
            rr, sec = np.hypot(du, dw), 2 * np.pi / nc
            phi = np.mod(np.arctan2(dw, du), sec)
            for k_ in range(nc):
                ang = phi + k_ * sec
                q = ctr.copy(); q[:, u] = c0[u] + rr * np.cos(ang); q[:, w] = c0[w] + rr * np.sin(ang)
                cyc_idx.append(tree.query(q, k=1)[1])
            kept = np.logical_or.reduce([kept[ix] for ix in cyc_idx])
        for mp in mirs:
            ma, at = "xyz".index(mp["axis"]), float(mp.get("at", 0.0))
            q = ctr.copy(); q[:, ma] = 2 * at - q[:, ma]
            ix = tree.query(q, k=1)[1]; mir_idx.append(ix)
            kept = kept | kept[ix]
        if ext is not None:
            ea = "xyz".index(ext); lo, hi = float(ctr[:, ea].min()), float(ctr[:, ea].max())
            nsl = max(5, min(25, int(round((hi - lo) / max(0.35 * h, 0.5))) + 1)) if hi > lo else 1
            for sv in np.linspace(lo, hi, nsl):
                q = ctr.copy(); q[:, ea] = sv
                ext_idx.append(tree.query(q, k=1)[1])
            kept = np.logical_or.reduce([kept[ix] for ix in ext_idx])
        def project(f):
            if cyc_idx: f = np.mean([f[ix] for ix in cyc_idx], axis=0)
            for ix in mir_idx: f = 0.5 * (f + f[ix])
            if ext_idx: f = np.mean([f[ix] for ix in ext_idx], axis=0)
            return f
        def project_t(z):  # the adjoint (transpose) of project: the gradient of a function of project(f) with respect to f
            if ext_idx: z = np.mean([np.bincount(ix, z, n) for ix in ext_idx], axis=0)
            for ix in mir_idx[::-1]: z = 0.5 * (z + np.bincount(ix, z, n))
            if cyc_idx: z = np.mean([np.bincount(ix, z, n) for ix in cyc_idx], axis=0)
            return z
        return ids, xyz, tets, X4, ctr, V, kept, project, project_t
    ids, xyz, tets, X4, ctr, V, kept, project, project_t = domain(path("mesh", "part-coarse.inp"), ms); n = len(tets); row = lambda a: np.searchsorted(ids, a)
    Vt, Vk0 = V.sum(), V[kept].sum(); free = np.nonzero(~kept)[0]
    if not Vt > 0: die(5, "the mesh has no volume: nothing to take material from")
    if ext is not None and np.ptp(ctr[:, ea := "xyz".index(ext)]) > 0:  # a prismatic domain has the same volume in every slab along the extrude axis; if not, the extruded layout cannot match the domain
        sv_ = slab_volumes(X4[:, :4, ea], V, 8)
        if sv_.min() < 0.6 * sv_.max(): log(f"WARNING: topology.extrude {ext!r} on a non-prismatic domain (volume per slab along {ext.upper()}: {sv_.min():.4g} to {sv_.max():.4g} mm3): the extruded layout is averaged over slabs that differ, and recon.py may refuse it")
    if Vk0 >= vf * Vt: die(5, f"kept volume {Vk0:.4g} mm3 ({Vk0 / Vt:.1%}) >= target volume {vf * Vt:.4g} mm3 ({vf:.1%}); shrink the bc/load/keep regions or raise volume_fraction")
    # the stop rule is convergence (below); max_iter is only a safety cap, so the minimum is the volume's own step count, with no tuned headroom
    need_it = math.ceil(math.log((vf * Vt - Vk0) / (Vt - Vk0)) / math.log(1 - er)) + 10  # volume steps down by (1-er) of the removable part each iteration, then 10 more iterations to judge convergence
    req_it = SIMPL_MIN_IT if method == "simpl" else need_it  # the stop rule is convergence (below); max_iter is only a safety cap, so the minimum is the volume's own step count (BESO), with no tuned headroom
    if CHECK and method == "simpl":
        print(f"max_iter {mi} is below the {req_it} SiMPL needs: use topology.max_iter >= {req_it}" if mi < req_it else f"max_iter {mi} covers the {req_it} SiMPL needs", flush=True)
        sys.exit(0 if mi >= req_it else 5)
    if CHECK:
        print(f"max_iter {mi} is below the {req_it} this layout needs (volume_fraction {vf}, er {er}, kept {Vk0 / Vt:.1%}): use topology.max_iter >= {req_it} (or raise er)" if mi < req_it
              else f"max_iter {mi} covers the {req_it} this layout needs (volume_fraction {vf}, er {er}, kept {Vk0 / Vt:.1%})", flush=True)
        sys.exit(0 if mi >= req_it else 5)
    if mi < req_it and method == "simpl": log(f"WARNING: max_iter {mi} is below the {req_it} SiMPL needs to judge convergence; the run may end unconverged")
    elif mi < req_it: log(f"WARNING: max_iter {mi} is too low for er {er} and volume_fraction {vf}: the volume needs about {need_it - 10} iterations to reach the target plus 10 to judge convergence and the compliance to settle; use max_iter >= {req_it} (or raise er) or the run ends unconverged")
    # filter weights w_ij = max(0, r - d_ij) over FREE centroids only (prevents BC/load stress singularities in kept zones from bleeding into the design space)
    def weights(c, rad):
        nf = len(c); tf = cKDTree(c); d = tf.sparse_distance_matrix(tf, rad, output_type="ndarray"); d = d[d["i"] != d["j"]]
        return coo_matrix((np.r_[rad - d["v"], np.full(nf, rad)], (np.r_[d["i"], np.arange(nf)], np.r_[d["j"], np.arange(nf)])), shape=(nf, nf)).tocsr()
    Wf = weights(ctr[free], rad)
    Vf = V[free]; WVf = Wf @ Vf
    m_ = S.get("material")
    if not isinstance(m_, dict) or not num(m_.get("E_MPa")) or not num(m_.get("nu")): die(5, f"setup.json material must have numeric E_MPa and nu, got {m_!r}")
    td = path("fea", "topo"); os.makedirs(td, exist_ok=True); solvers.clear(td)
    some = solvers.repeats(path("fea", "coarse", "job.inp"))  # a load case that is zero or an earlier one reversed is not solved: it follows from the others
    base = some[0].decode("utf-8") if some else open(path("fea", "coarse", "job.inp"), encoding="utf-8").read(); open(path("fea", "topo", "job.inp"), "w", encoding="utf-8").write(base)
    decks = Decks(base.split("\n"), ids, tets, f"{m_['E_MPa'] * xmin ** pen:.9g}, {m_['nu']}", m_["nu"], ext is not None)
    too_long = f"stopped at the {contract.RUN_LIMIT_S / 60:g} min run time limit and had not finished. Set RUN_TIME_LIMIT_MIN higher, or use a coarser mesh or fewer contacts, then submit again"
    sv, series = solvers.choose(path("fea", "topo", "job.inp"), len(ids), solvers.Series.FIELDS), None
    def ccx_for(why):  # CalculiX takes the rest of the run
        if why not in (solvers.NONE, solvers.OFF): log(f"CalculiX solves the iterations: {why}")
        return solvers.CalculiX(why)
    if sv.ran == "calculix": sv = ccx_for(sv.why)
    def cases(E, some):  # the energies of the solved steps -> of every load case of the setup
        return E[[i for i, _ in some[1]]] * np.abs([[s] for _, s in some[1]]) if some else E
    def switched():  # the processor took over from the GPU program
        nonlocal sv
        if series.solver is not sv: sv = series.solver; log(f"{sv.name}: {sv.gpu_note}")
    def solve(x, corner=False, moves=False):  # the strain energy of each element: (load cases of the setup, elements)
        return cases(solve_deck(x, corner, moves), some)
    def solve_deck(x, corner, moves):  # the same for the steps of the deck
        nonlocal sv, series
        if sv.ran == "external":
            try:
                series = series or solvers.Series(sv, td, len(ids), n, decks.steps, THREADS, QT0)
                E = series.solve(np.where(x > .5, 1, xmin ** pen), displacement=moves)
                switched()
                return E
            except solvers.Failed as e: sv = ccx_for(str(e))
            except contract.RunLimitHit: die(2, f"ERROR: {sv.name} {too_long}")
        solvers.clear(td); used, nn = decks.write(x, corner, moves)
        pr_ = subprocess.Popen([CCX, "-i", "job"], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=sv.env(sv.threads(THREADS, 3 * nn)), encoding="utf-8", errors="replace")
        try: so_, se_ = contract.wait_limited(pr_, QT0)  # the same run time limit and kill as engine.py
        except contract.RunLimitHit: die(2, f"ERROR: ccx {too_long}")
        sv.done(so_); open(path("fea", "topo", "ccx.log"), "w", encoding="utf-8").write(so_ + se_)
        if pr_.returncode or not os.path.exists(path("fea", "topo", "job.dat")): die(2, f"ccx FAILED rc={pr_.returncode}{'' if '*ERROR' in so_ + se_ else ': ' + contract.crash_words(pr_.returncode)}; see fea/topo/ccx.log")
        return read_else(path("fea", "topo", "job.dat"), decks.steps, used)

    cparts = ([f"cyclic {cyc['n']}x around {cyc['axis'].upper()}"] if cyc else []) + ([f"extrude {ext.upper()}"] if ext else []) + [f"mirror {m['axis'].upper()}={m.get('at', 0):g}" for m in mirs]
    ctext = ", ".join(cparts) if cparts else "none"
    log(f"start: {n} elements, {int(kept.sum())} kept ({Vk0 / Vt:.1%} vol), target volume fraction {vf}, filter {rad:g} mm, er {er}, max_iter {mi}, penalty {pen}, constraints: {ctext}")
    def sensitivity(E, x):  # the strain energy per volume, filtered
        a = E.sum(0) / np.where(x > .5, 1, xmin) / V; af = np.zeros(n); af[free] = (Wf @ (Vf * a[free])) / WVf
        return af
    res, stiffest, drafted = None, False, {}
    if sv.ran == "external" and method != "beso":  # SiMPL: continuous densities, which only a series solver takes (the CalculiX decks hold solid and void)
        def ssolve(f, **kw):
            nonlocal series
            series = series or solvers.Series(sv, td, len(ids), n, decks.steps, THREADS, QT0)
            E = series.solve(f, **kw); switched()
            return cases(E, some)
        def coarse_layout():  # the layout of a mesh with elements START times larger, as densities on this mesh, or None with the reason in the log
            inp, sd = path("mesh", "part-start.inp"), path("fea", "start"); no = lambda why: log(f"no coarse start, the search starts on the full mesh: {why}")
            if not os.path.exists(inp) or not os.path.exists(os.path.join(sd, "job.inp")): return no(f"the part cannot be meshed with elements of {START * ms:g} mm")
            c_ids, _, c_tets, _, cc, Vc, held, pc, ptc = domain(inp, START * ms); share = Vc[held].sum() / (vf * Vc.sum()); fc = cc[~held]
            if share >= .5 or len(fc) < 2: return no(f"with elements of {START * ms:g} mm those that must stay take {share:.0%} of the target volume")
            near = cKDTree(fc).query(fc, k=2)[0][:, 1].max(); s2 = solvers.choose(os.path.join(sd, "job.inp"), len(c_ids), solvers.Series.FIELDS)
            if s2.ran != "external": return no(s2.why)
            job = os.path.join(sd, "job.inp"); again = solvers.repeats(job); deck = again[0] if again else oskit.read(job)  # as `some`: its deck has every load case
            if again: open(job, "wb").write(deck)
            t = time.time(); sc = None
            try: sc = solvers.Series(s2, sd, len(c_ids), len(c_tets), len(re.findall(rb"(?m)^\*STEP", deck)), THREADS, QT0); lay = simpl(lambda f, **kw: cases(sc.solve(f, **kw), again), Vc, held, weights(fc, rad if near < rad else 1.05 * near), pc, ptc, vf, mi, cycles, lambda _: None, draft=True)
            except solvers.Failed as e: return no(str(e))
            finally:
                if sc and sc.proc.poll() is None: sc.close()
            d, i = cKDTree(cc).query(ctr, k=4); w = 1 / np.maximum(d, 1e-9); drafted.update(elements=len(c_tets), iterations=len(lay[2]))
            log(f"coarse start: {len(c_tets)} elements of {START * ms:g} mm, {len(lay[2])} design steps, {time.time() - t:.1f} s")
            return (w * lay[5][i]).sum(1) / w.sum(1)
        try:
            cycles = 2 if early and cycles is None else 1 if cycles is None else cycles; lay0 = coarse_layout() if early else None
            if early and lay0 is None and T.get("cycles") is None: cycles = 1
            log(f"SiMPL: {cycles or 'converged'} solver iteration(s) per design step")
            res = simpl(ssolve, V, kept, Wf, project, project_t, vf, mi, cycles, log, lay0)
        except solvers.Failed as e: sv = ccx_for(str(e)); series = None; log("BESO with CalculiX instead of SiMPL")
        except contract.RunLimitHit: die(2, f"ERROR: {sv.name} {too_long}")
    if res is not None: method = "simpl"; x, E, hist, conv = res[:4]  # x: the filtered densities
    else: method = "beso"; x = np.ones(n); hist, Cs, conv = [], [], False
    Vk = Vt; prev = gain = None; best = math.inf, None, None  # the stiffest shape at the target volume: its compliance, iteration, elements
    every = max(1, round(math.log(1 - FULL_AFTER) / math.log(1 - er)))  # 8 iterations at er 0.02, 2 at 0.1
    for it in range(mi if res is None else 0):
        shrinks = every > 1 and it < need_it - 10 and sv.ran == "calculix" and 4 in decks.base; corner = shrinks and gain is not None and it % every > 0; last10 = len(Cs) >= 9 and not corner  # Cs: the compliances of the full elements in a row; corner nodes only read a few % stiffer
        E = solve(x, corner, last10); C = 2 * E.sum(); Cs = [] if corner else Cs + [C]; vnow = V[x > .5].sum() / Vt
        hist.append({"it": it, "vf": vnow, "compliance": C, **({"corner_nodes": True} if corner else {})})
        if Vk == vf * Vt and not corner and C < best[0]: best = C, it, x
        if it % 5 == 0: log(f"iter {it}: vf {vnow:.4f} compliance {C:.6g}{' (corner nodes only, reads a few percent stiffer)' if corner else ''}")
        if len(Cs) >= 10 and all(h["vf"] <= vf * 1.005 for h in hist[-10:]) and abs(np.mean(Cs[-5:]) - np.mean(Cs[-10:-5])) / np.mean(Cs[-5:]) < 0.005: conv = True; break
        af = sensitivity(E, x)
        if corner: af *= gain
        elif shrinks:  # the same shape on the corner nodes: how much each place is under-rated there, more where it bends (C3D4 is too stiff in bending)
            low = sensitivity(solve(x, True), x); gain = np.where(low > 1e-6 * low.max(), np.clip(af / np.maximum(low, 1e-300), .2, 5), 1)
        af = project(af)
        if prev is not None: af = (af + prev) / 2
        prev = af
        Vk = max(vf * Vt, Vk0 + (Vk - Vk0) * (1 - er))
        o = free[np.argsort(-af[free])]; k = int(np.argmin(abs(np.r_[Vk0, Vk0 + np.cumsum(V[o])] - Vk)))  # k highest-alpha free elements, closest to Vk
        x = np.full(n, xmin); x[kept] = 1; x[o[:k]] = 1
    if res is None and not conv: E = solve(x, moves=True)  # else the last solve was of this very shape
    if res is None and (stiffest := best[0] < 0.999 * 2 * E.sum()): x = best[2]; E = solve(x, moves=True)  # a thin member that breaks while the layout settles leaves the last shape softer than an earlier one
    if series: series.close()
    clear_start()
    Cf = 2 * E.sum(); sol = x > .5; vfin = float(V @ x / Vt) if res is not None else V[sol].sum() / Vt  # SiMPL: the volume of the densities; its solid set is r > 0.5
    C0 = hist[0]["compliance"]; rho = m_.get("density_t_mm3")
    if not (C0 > 0 and math.isfinite(Cf)): die(5, "the loads do no work on the part (compliance 0): there is no stiffness to keep, so no layout to find")
    out = {"volume_fraction_target": vf, "volume_fraction": vfin, "kept_volume_fraction": float(Vk0 / Vt), "iterations": len(hist), "converged": conv, "compliance0": C0, "compliance": Cf, "compliance_ratio": Cf / C0,
           "elements": n, "solid_elements": int(sol.sum()), "kept_elements": int(kept.sum()), "mass_kg": rho * V[sol].sum() * 1000 if rho else None,
           "domain_mass_kg": rho * Vt * 1000 if rho else None, "filter_mm": rad, "keep": keep_names, "cyclic": cyc, "extrude": ext, "mirror": mir, "solver": solvers.info(sv), "method": method, **({"cycles": cycles, "coarse_start": drafted or None} if method == "simpl" else {}), "history": hist}
    jwrite(path("fea", "topo", "topo.json"), out, indent=2); jwrite(path("fea", "topo", "density.json"), sol.astype(int).tolist())
    # surface of the solid set -> cad/topo.stl and viz/topo.json
    Tr = boundary(ids, xyz, tets[sol]); p = xyz[row(Tr)]; nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    with open(path("cad", "topo.stl"), "w", encoding="utf-8") as f:
        f.write("solid topo\n")
        for q, nv in zip(p, nrm): f.write(f"facet normal {nv[0]:.6g} {nv[1]:.6g} {nv[2]:.6g}\n outer loop\n" + "".join(f"  vertex {v[0]:.6g} {v[1]:.6g} {v[2]:.6g}\n" for v in q) + " endloop\nendfacet\n")
        f.write("endsolid topo\n")
    used = np.unique(Tr); vm = np.full(int(ids.max()) + 1, -1); vm[used] = np.arange(len(used))
    D = solvers.result_blocks(td).get("DISP", []); fields = {}
    if D:
        u_ = np.zeros(len(vm))
        for b in D: b = b[b[:, 0] < len(vm)]; i_ = b[:, 0].astype(np.int64); u_[i_] = np.maximum(u_[i_], np.linalg.norm(b[:, 1:4], axis=1))  # the farthest each point moves in any load case; a node with no result row moves 0
        fields["umag"] = [float(f"{u:.4g}") for u in u_[used]]
    jwrite(path("viz", "topo.json"), {"tag": "topo", "units": "mm, MPa", "vertices": np.round(xyz[row(used)], 4).ravel().tolist(), "triangles": vm[Tr].ravel().tolist(),
           "face_ids": [-1] * len(Tr), "fields": fields, "ranges": {k: [min(v), max(v)] for k, v in fields.items()}, "excluded": []}, separators=(",", ":"))
    mk = lambda v: f"{v:.4g} kg" if v is not None else "n/a"
    contract.splice_report(path("report.md"), "topo", "\n".join([f"## Topology optimisation ({'SiMPL' if method == 'simpl' else 'BESO'})", "", f"Target volume fraction {vf}, reached {vfin:.4f}. Layout mass {mk(out['mass_kg'])} of a meshed domain {mk(out['domain_mass_kg'])} (from the tet mesh volume, which differs slightly from the CAD volume). "
        f"Compliance {Cf:.5g} vs {C0:.5g} for the full domain (ratio {Cf / C0:.3f}). {len(hist)} iterations, {'converged' if conv else 'stopped at max_iter (not converged)'}.{f" The search started from the layout of a mesh with {drafted['elements']} elements ({drafted['iterations']} iterations)." if drafted else ''}{f' The shape is that of iteration {best[1]}, the stiffest at the target volume.' if stiffest else ''} "
        f"Filter {rad:g} mm, {int(kept.sum())} of {n} elements kept solid ({Vk0 / Vt:.1%} vol: {', '.join(keep_names) or 'bc and load regions only'}), constraints: {ctext}. Solved by {sv.name}{f' {sv.version}' if sv.version else ''}{'' if sv.why in (solvers.NONE, solvers.OFF) else f' ({sv.why})'}."
        + (" Rows with * are solved on the corner nodes of the elements, which reads a few percent stiffer; the other rows and the final shape on the full elements." if any("corner_nodes" in h for h in hist) else ""), "", "| Iteration | Volume fraction | Compliance |", "|---|---|---|",
        *[f"| {h['it']}{'*' * ('corner_nodes' in h)} | {h['vf']:.4f} | {h['compliance']:.5g} |" for h in hist if h["it"] % 5 == 0 or h is hist[-1]], f"| final | {vfin:.4f} | {Cf:.5g} |", "",
        contract.TOPO_LAYOUT_LINE]))
    log(f"end: vf {vfin:.4f}, compliance ratio {Cf / C0:.3f}, {len(hist)} iterations, {'converged' if conv else 'NOT converged'}, {int(sol.sum())} solid elements")
    sys.exit(0 if conv else 1)

try: main()
except SystemExit: raise
except Exception: die(2, "unexpected failure: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:]))
