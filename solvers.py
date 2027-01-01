"""One interface to the programs that solve a deck: same model in, same results out (CONTRACT.md, "Solvers").
CalculiX is always there. An external solver is a separate program found through a manifest; choose() takes it when it is installed,
able to read every word of the deck and to write every field the run needs, else CalculiX, and says why.
engine.py runs what choose() returns; a warm update hands the job to an external program that stays alive (External.serve). It, viz.py and fatigue.py read the results through result_blocks(), eigenvalues() and prints()."""
import contextlib, json, math, os, queue, re, shutil, struct, subprocess, threading, time
from pathlib import Path
import numpy as np
import arrays, contract, oskit, settings

FORMAT = 1  # of the manifest and of job.json
RESULT, FRD, DAT, JUDGED = "job.res", "job.frd", "job.dat", "judged.npz"
CONTACT = ("contact_pressure", "contact_force")
RUN_FILES = (RESULT, RESULT + ".tmp", FRD, DAT, JUDGED, "job.sta", "job.cvg", "ccx.log", "external.log", "external-gpu.log")  # what a solve leaves in fea/<tag>

# --- what a deck needs -------------------------------------------------------------------------------------------------------------
BASIC = {"heading", "include", "node", "nset", "elset", "surface", "material", "elastic", "density", "solid_section", "boundary", "cload", "dload", "step", "end_step",
         "surface_interaction", "surface_behavior", "element", "node_file", "el_file", "contact_file", "node_print", "el_print", "contact_print", "section_print"}
PLAIN = {"contact_pair": "contact", "steps": "several load steps", "materials": "several materials", "centrif": "centrifugal loads", "boundary_fixed": "a locked bolt preload", "perturbation": "vibration of a preloaded part", "nlgeom": "large deflection",
         "element_s6": "shell elements", "element_springa": "springs", "element_spring1": "springs", "element_spring2": "springs", "spring": "springs", "grav": "gravity", "boundary_value": "supports that move", "equation": "coupling equations", "rigid_body": "rigid couplings",
         "tie": "bonded faces", "transform": "supports in a cylindrical system", "frequency": "natural frequencies", "buckle": "buckling", "buckle_preload": "buckling of a preloaded part", "shell_section": "shell elements", "static": "static analysis",
         "heat_transfer": "temperatures over time", "heat_transfer_steady": "steady temperatures", "uncoupled_temperature-displacement": "temperatures and stresses in one run", "conductivity": "heat conduction",
         "specific_heat": "heat storage", "expansion": "thermal expansion", "film": "film cooling", "dflux": "heat loads", "gap_conductance": "heat through contact", "initial_conditions": "a start temperature",
         "amplitude": "loads over time", "time_points": "results at set times", "plastic": "plasticity", "kinematic_hardening": "kinematic hardening", "hyperelastic": "rubber materials", "orientation": "material directions",
         "elastic_ortho": "materials with direction-dependent stiffness", "elastic_engineering_constants": "orthotropic materials", "dynamic": "motion over time", "damping": "damping"}


def deck_words(path, files=None):
    """What a solver has to read for this deck: its keywords and a few parameters (the table in CONTRACT.md), its include files too. files: a list that gets every file it is made of."""
    words, count, seen = set(), {"*STEP": 0, "*MATERIAL": 0}, set()

    def moves(c):  # the 4th field of a *BOUNDARY data line is a value other than 0 (a field that is no number is not one)
        try: return len(c) > 3 and bool(c[3].strip()) and float(c[3]) != 0
        except ValueError: return False

    def read(p, depth=0):
        key_ = os.path.normcase(os.path.abspath(p))
        if key_ in seen or depth > 32: raise ValueError(f"the deck includes {Path(p).name} in a loop")  # a file that includes itself (or one that includes it) would recurse without end
        seen.add(key_)
        try: read_one(p, depth)
        finally: seen.discard(key_)  # the files above this one only: two files may both include a third

    def read_one(p, depth):
        data = b"\n" + oskit.read(p); dload = False
        if files is not None: files.append(p)
        for m in re.finditer(rb"\n(\*[^*\r\n][^\r\n]*)", data):
            key, *par = [x.strip() for x in m.group(1).decode("latin-1").split(",")]
            key = " ".join(key.upper().split()); par = {k.strip().upper(): v.strip() for k, _, v in (x.partition("=") for x in par)}
            w = key[1:].lower().replace(" ", "_"); dload |= key == "*DLOAD"
            if key in count: count[key] += 1
            if w not in BASIC: words.add("heat_transfer_steady" if w == "heat_transfer" and "STEADY STATE" in par else w)
            if key == "*INCLUDE": read(p.parent / par["INPUT"].strip('"'), depth + 1)
            elif key == "*ELEMENT" and (t := par.get("TYPE", "").lower()) != "c3d10": words.add(f"element_{t}")
            elif key == "*ELASTIC" and par.get("TYPE", "ISO").upper() != "ISO": words.add("elastic_" + par["TYPE"].lower().replace(" ", "_"))
            elif key == "*BOUNDARY" and "FIXED" in par: words.add("boundary_fixed")
            elif key == "*PLASTIC" and par.get("HARDENING", "").upper() == "KINEMATIC": words.add("kinematic_hardening")
            elif key == "*STEP": words.update({"NLGEOM": "nlgeom", "PERTURBATION": "perturbation"}[k] for k in par if k in ("NLGEOM", "PERTURBATION") and par[k].upper() != "NO")
            if key == "*BOUNDARY" and any(moves(x.split(b",")) for x in data[m.end():].split(b"\n*", 1)[0].split(b"\n")): words.add("boundary_value")  # a support that moves
        if dload: words.update(w for w in ("centrif", "grav") if re.search(rb"(?i),\s*%s\b" % w.encode(), data))

    read(Path(path))
    return words | ({"steps"} if count["*STEP"] > 1 else set()) | ({"materials"} if count["*MATERIAL"] > 1 else set()) | ({"buckle_preload"} if {"buckle", "static"} <= words else set())


def in_words(words):
    return ", ".join(dict.fromkeys(PLAIN.get(w, w.replace("_", " ")) for w in sorted(words)))


MODE_STRESS = ("harmonic", "random", "shock")  # the analyses that read the stress of each mode


def needs(analysis, items=(), preload=False):  # (the result fields a run cannot do without, those it uses when they are there); items: Connections.items; preload: static steps come before the modes
    if analysis == "thermal": return ["temperature", "heat_flux"], []
    if analysis in ("modal", "buckle", *MODE_STRESS):
        must, want = ["eigenvalues", "mode_shape"] + ["stress"] * (analysis in MODE_STRESS), ["participation", "effective_mass"] * (analysis != "buckle")
        if not preload: return must, want
        m, w = needs("static", items); return must + [f for f in m if f not in must], want + w
    kinds = {it["type"] for it in items}; rf = bool(kinds & {"bolt", "pin", "support", "bonded"})
    return ["displacement", "stress"] + ["temperature", "heat_flux"] * (analysis == "thermal_stress") + ["reactions"] * rf + ["contact_pressure", "contact_force"] * ("contact" in kinds), ["reactions"] * (not rf)


# --- an external program that stays alive ------------------------------------------------------------------------------------------
def resident(cmd, log, more=lambda line: 0, **how):  # (the process, a queue with the lines it prints and None when it has ended). It takes its jobs on stdin; what it says on stderr goes to the file `log` of the data folder. more(line): the number of raw bytes behind this line, which come as the next entry
    f = contract.data_home() / log; f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and f.stat().st_size > 1 << 20: f.write_bytes(b"")
    with open(f, "ab") as err: p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, **how)
    said = queue.Queue()

    def listen():
        for line in p.stdout:
            said.put(line)
            if n := more(line): said.put(p.stdout.read(n))
        said.put(None)

    threading.Thread(target=listen, daemon=True).start(); return p, said


def send(p, job, *data):  # one job as one line, and behind it the bytes of its files. In a thread: a program that hangs reads nothing, and a long job would wait for it
    def write():
        try:
            for b in (json.dumps(job).encode() + b"\n", *data): p.stdin.write(b)
            p.stdin.flush()
        except (OSError, ValueError): pass  # it is gone, and the end of its output says so

    threading.Thread(target=write, daemon=True).start()


_R = {"p": None, "cmd": None, "said": None, "job": None}  # the solver that stays alive: its process, its command, the lines it said, the job it works on
_G = dict(_R)  # the same for its GPU program: both can stay alive side by side
_LOCK = threading.RLock()  # re-entrant: serve() holds it while start() calls stop()


def stop(slot=None):  # the next warm update starts it again. slot: only the program of _R or _G, else both
    if slot is None: stop(_G); slot = _R
    with _LOCK:
        p = slot["p"]; slot.update(p=None, cmd=None, said=None, job=None)
    if p is None: return
    if p.poll() is None: oskit.kill_tree(p.pid)
    try: p.stdin.close()
    except (OSError, ValueError): pass
    try: p.wait(5)
    except subprocess.TimeoutExpired: pass


class Served:
    """One job of the solver that stays alive, with what engine.run_solver uses of a subprocess.Popen. When the program ends in the middle of it, the program's exit code is the job's."""
    def __init__(self, cmd, out, slot):
        self.slot = slot; self.args, self.pid, self.returncode, self.said, self._p, self._end, self._text = cmd, slot["p"].pid, None, "", slot["p"], threading.Event(), []  # said: what it printed, whole once the job is done; so_far() while it runs
        threading.Thread(target=self._listen, args=(slot["said"], open(out, "ab") if out else contextlib.nullcontext()), daemon=True).start()

    def _listen(self, said, f):
        code, text = 1, self._text
        try:
            with f as f:
                while (line := said.get()) is not None and not (end := re.match(rb"@done (-?\d+)\s*$", line)):
                    text.append(line)
                    if f: f.write(line); f.flush()
            if line is not None: code = int(end[1])
            else:
                try: code = self._p.wait(5) or 1  # it ended without a word: not done, whatever it says (on Linux the one who kills a process takes its exit code, and 0 is left here)
                except subprocess.TimeoutExpired: self.kill()  # it closed its output and went on
        finally: self.said = self.so_far(); self.returncode = code; self._end.set()

    def so_far(self): return b"".join(self._text).decode("utf-8", "replace")

    def wait(self, timeout=None):
        if not self._end.wait(timeout): raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode

    def kill(self): oskit.kill_tree(self.pid)


# --- the providers -----------------------------------------------------------------------------------------------------------------
def ccx_bytes(nodes, contact=False, shell=False):
    """The peak memory of CalculiX on a mesh of this many nodes. The factor of a solid grows as nodes^(4/3). The numbers lie above every peak stored in our results
    (155 runs up to 224,000 nodes, 2026-12-24; nearest: 1.89 GB at 51,276, 8.79 GB at 197,824, a shell 1.79 GB at 33,773); the dense equations of a remote load come on top (engine.py)."""
    return 0.3e9 + (1600 if shell else 1000 if contact else 900) * nodes ** (4 / 3)


def ccx_nodes(memory): return max((memory - 0.3e9) / 900, 1) ** 0.75  # the nodes of a solid that fit into so many bytes


# CalculiX with SPOOLES factors the same matrix again for every load step. A linear step whose loads are 0, or those of an earlier step with the same or the other sign, is written from that step instead of solved.
SHORT = "short"  # the deck without those steps, and what CalculiX writes for it: short.*. job.inp stays whole, whatever becomes of the run
LINEAR = {"steps", "static", "materials", "grav", "centrif", "element_s6", "shell_section", "element_spring1", "element_spring2", "spring", "equation", "rigid_body", "tie", "transform", "orientation", "elastic_ortho", "elastic_engineering_constants"}  # the deck words with which the result follows the load in proportion
_STEP = re.compile(r"\*STEP\n\*STATIC\n((?:\*CLOAD, OP=NEW\n(?:[^*\n]+\n)+)?(?:\*DLOAD, OP=NEW\n(?:[^*\n]+\n)+)?)"
                   r"((?:\*NODE PRINT, NSET=[^,\n]+(?:, FREQUENCY=\d+)?(?:, GLOBAL=YES)?\n(?:U|RF)\n)*\*NODE FILE(?:, FREQUENCY=\d+)?\nU\n\*EL FILE(?:, FREQUENCY=\d+)?\nS\n)\*END STEP\n")  # all that such a step may hold: (loads, output)
_ROW = re.compile(rb"( *\d+)((?: [ -]\d\.\d{6}(?:E[+-]\d\d|[+-]\d{3})){3})(\s*[LG]?\s*)")  # of a table in job.dat


def repeats(path):
    """(the deck without the steps that need no solve, [(step of that deck, sign: 1, -1 or 0)] for each step of the whole one, the tables a step prints), or None: every step is solved."""
    head, *steps = re.split(r"(?m)^(?=\*STEP)", oskit.read(path).decode("latin-1")); M = [_STEP.fullmatch(s) for s in steps]
    if not 1 < len(M) < 10 or not all(M) or any(m[2] != M[0][2] or re.findall(r"\*.+", m[1]) != re.findall(r"\*.+", M[0][1]) for m in M): return None  # below 10: the width of the time in job.frd
    plan, solved = [], []
    for m, step in zip(M, steps):
        rows = [[x.strip() for x in l.split(",", 3)] for l in m[1].splitlines() if l[0] != "*"]
        try: size = [float(r[2]) for r in rows]
        except (IndexError, ValueError): return None
        at, now = [(r[:2], r[3:]) for r in rows], [r[2] for r in rows]; back = [v if not x else v[1:] if v[0] == "-" else "-" + v for v, x in zip(now, size)]
        plan.append((0, 0) if not any(size) else next(((i, s) for i, (a, v, _) in enumerate(solved) if a == at for s, w in ((1, now), (-1, back)) if v == w and (s > 0 or not any("CENTRIF" in c for c, _ in at))), (len(solved), 1)))
        if plan[-1] == (len(solved), 1): solved.append((at, now, step))
    if not 0 < len(solved) < len(M) or not deck_words(path, files := []) <= LINEAR: return None
    cards = [c for t in (head.encode("latin-1"), *map(oskit.read, files[1:])) for c in re.findall(rb"\n(\*[^\r\n]*)", b"\n" + t)]  # of the model, its include files too
    if any(re.match(rb"\*\*|\*[A-Z -]*[a-z]|\*[CD]LOAD", c) or b"NONLINEAR" in c.upper() for c in cards): return None  # a comment can hide a row from deck_words, and a load of the model acts in every step
    return (head + "".join(s for *_, s in solved)).encode("latin-1"), plan, M[0][2].count("*NODE PRINT")


def tidy(d):  # the short deck of a run in d and its files
    for f in Path(d).glob(SHORT + ".*"):
        try: f.unlink()
        except OSError: pass  # still held by a program that is ending: the next solve removes it


def _frd_block(b, old, new, sign):  # one result block of job.frd behind its first word: old, new = (its number in the file, its step)
    first = lambda n, s: b"%26d%12d%12d          \n  100CL%5d %d.000000000" % (n, 1, s, 100 + s, s); last = lambda s: b"%5d%12d" % (s, 1)
    top, rest = b.split(b"\n -4", 1); i = rest.index(b"\n -1") + 1; data = rest[i:-3]; w = data.index(b"\n") + 1; name = rest.split(None, 1)[0]
    if not top.startswith(first(*old)) or not top.endswith(last(old[1])) or not rest.endswith(b"\n -3") or w % 12 != 2: raise ValueError("job.frd: the head of a block")
    q = np.frombuffer(bytearray(data), np.uint8).reshape(-1, w); v = q[:, 13:-1].reshape(len(q), -1, 12); mid = top[len(first(*old)):-17]
    if len(q) != int(mid.split()[0]) or (q[:, :3] != list(b" -1")).any() or (q[:, -1] != 10).any() or (v[..., [2, 8]] != list(b".E")).any() or not np.isin(v[..., 0], list(b" -")).all(): raise ValueError("job.frd: the rows of a block")
    if not sign: v[...] = list(b" 0.00000E+00")
    elif sign < 0 and name != b"ERROR": v[..., 0] = np.where((v[..., 0] == 45) | (v[..., [1, 3, 4, 5, 6, 7]] == 48).all(-1), 32, 45)  # the error estimate is a share: it has no sign
    return name, b"".join((first(*new), mid, last(new[1]), b"\n -4", rest[:i], q.tobytes(), b" -3"))


def _dat_step(c, old, new, sign, tables):  # one step of job.dat
    flip = lambda m: b"  0.000000E+00" if not sign else m[0] if sign > 0 else b"  " + m[2] if m[1] == b"-" or not float(m[2][:8]) else b" -" + m[2]
    out, n = [], 0
    for l in c.splitlines(True):
        if m := _ROW.fullmatch(l): l = m[1] + re.sub(rb" ([ -])(\d\.\d{6}.{4})", flip, m[2]) + m[3]
        elif re.fullmatch(rb" (?:forces|displacements) \([^)]+\) for set \S+ and time  0\.%d000000E\+01\s*" % old, l): n += 1; l = l.replace(b"time  0.%d" % old, b"time  0.%d" % new)
        elif re.fullmatch(rb" +S T E P +%d\s*" % old, l): l = l.replace(b"%d" % old, b"%d" % new)
        elif l.strip() and l.split() != [b"INCREMENT", b"1"]: raise ValueError("job.dat: a line that no table has")
        out.append(l)
    if n != tables: raise ValueError("job.dat: the tables of a step")
    return b"".join(out)


def fill_in(d, plan, tables):  # job.frd and job.dat of the whole deck from those of the short one; ValueError when these do not look as expected
    n, end = max(i for i, _ in plan) + 1, b"\n 9999\n"
    head, *B = oskit.read(os.path.join(d, SHORT + ".frd")).split(b"\n    1PSTEP")
    if len(B) != 3 * n or not B[-1].endswith(end): raise ValueError("job.frd: the number of blocks")
    B[-1] = B[-1][:-len(end)]; first, *T = re.split(rb"(?<!\r)(?=\r?\n {24}S T E P )", oskit.read(os.path.join(d, SHORT + ".dat")))
    if first.strip() or len(T) != n and (T or tables): raise ValueError("job.dat: the number of steps")
    with open(os.path.join(d, SHORT + ".frd.tmp"), "wb") as f, open(os.path.join(d, SHORT + ".dat.tmp"), "wb") as g:
        f.write(head); g.write(first)
        for s, (i, sign) in enumerate(plan):
            for j, want in enumerate((b"DISP", b"STRESS", b"ERROR")):
                name, b = _frd_block(B[3 * i + j], (3 * i + j + 1, i + 1), (3 * s + j + 1, s + 1), sign)
                if name != want: raise ValueError("job.frd: the order of the blocks")
                f.write(b"\n    1PSTEP"); f.write(b)
            if T: g.write(_dat_step(T[i], i + 1, s + 1, sign, tables))
        f.write(end)
    for x in (DAT, FRD): os.replace(os.path.join(d, SHORT + x[3:] + ".tmp"), os.path.join(d, x))


class CalculiX:
    ran, name, short, version, log = "calculix", "CalculiX", "ccx", None, "ccx.log"
    PHASES = (("number of equations", 0.1), ("Decascading", 0.2), ("Determining the structure", 0.3), ("Factoring", 0.5), ("Calculating", 0.8), ("Job finished", 1.0))  # its stdout lines, in the order it prints them

    def __init__(self, why): self.why, self.points_alone, self.whole, self.short_run = why, False, False, None  # whole: every step is solved; short_run: (folder, plan, tables) of a run of the short deck

    def prepare(self, d, job):
        """points_alone: CalculiX 2.24 writes a 14th value into the 13 of a yielding point when temperature or motion is solved along (incplas_lin.f, line 448; incplas.f has the guard).
        It lands on the plastic strain of the next point. One thread computes that point afterwards; with several, the first point of each thread stays elastic and its neighbours yield up to 3 % too much."""
        for f in (RESULT, RESULT + ".tmp"): _remove(d, f)  # of an external solver that failed on this level: only the solver that ran leaves a result
        deck = oskit.read(os.path.join(d, "job.inp")) if os.path.exists(os.path.join(d, "job.inp")) else b""
        self.points_alone = b"*PLASTIC" in deck and (b"TEMPERATURE-DISPLACEMENT" in deck or b"*DYNAMIC" in deck)
        tidy(d); some = None if self.whole or not deck or contract.fast_ccx() else repeats(os.path.join(d, "job.inp"))  # the build with MKL keeps its factorization from step to step
        self.short_run = some and (d, *some[1:])
        if some: oskit.write(os.path.join(d, SHORT + ".inp"), some[0])
        return [contract.ccx_exe(), "-i", SHORT if some else "job"]

    def serve(self, cmd, d, out=None): return None  # it does one job per process

    @staticmethod
    def threads(cores, equations):  # how many of the cores to use on a model of this size: a small matrix is done sooner by few of them
        """Measured on 8 cores: 8,300 temperatures (60 time steps) took 24.7 s with 2 threads and 38 s with 8 in the ordinary build, 6.9 s with 4 and 8.1 s with 8
        in the user's own MKL build (contract.fast_ccx). Larger models lost nothing with all 8 (25,000 static, 15,000 contact, 19,000 temperatures in the MKL build), most gained."""
        return min(cores, 4 if contract.fast_ccx() else 2) if equations < 10000 else cores

    def env(self, threads):  # KMP_BLOCKTIME=0 stops MKL's libiomp5md spin-wait from starving ccx's libgomp/pthreads (no-op on stock SPOOLES)
        return dict(os.environ, **{k: os.environ.get(k, str(threads)) for k in ("OMP_NUM_THREADS", "CCX_NPROC_EQUATION_SOLVER", "CCX_NPROC_STIFFNESS")}, KMP_BLOCKTIME=os.environ.get("KMP_BLOCKTIME", "0"), **({"CCX_NPROC_RESULTS": "1"} if self.points_alone else {}))

    def memory(self, nodes):  # bytes a solve of this many nodes takes at its peak
        return ccx_bytes(nodes)

    def progress(self, text, d=None):  # (share done 0-1, words or None) from its stdout so far (ccx buffers it, so phases can show late); d: its folder, where a solve in many steps says how much load it has reached
        return d and ccx_share(d) or (max([f for s, f in self.PHASES if s in text] or [0.0]), None)

    def where(self, d, text):  # where a long solve is, in words
        return ccx_progress(os.path.join(d, (SHORT if self.short_run else "job") + ".sta"))

    def done(self, text):  # False: the steps left out could not be written, so the whole deck has to be solved
        self.version = (re.search(r"CalculiX Version (\S+?),", text) or [None, None])[1]
        if not self.short_run: return
        (d, *how), self.short_run = self.short_run, None
        try:
            if "Job finished" in text: fill_in(d, *how)
            elif os.path.exists(sta := os.path.join(d, SHORT + ".sta")):  # how far it came, with the steps of the whole deck: engine.level_solve says it
                oskit.write(os.path.join(d, "job.sta"), re.sub(rb"(?m)^( *)(\d+)(?= +\d)", lambda m: m[1] + b"%d" % (how[0].index((int(m[2]) - 1, 1)) + 1), oskit.read(sta)))
        except (OSError, ValueError, IndexError, MemoryError): self.whole = True; return False
        finally: tidy(d)


class External:
    ran, log, slot, err_log = "external", "external.log", _R, "solver.log"
    backend = device_mb = gpu_note = cpu = None  # what done() read: "cpu" or "ocl" and the peak of the GPU's memory; why the GPU did not solve this; cpu: Gpu only
    gpu_cmd, gpu_env, folder = None, {}, Path(".")

    def __init__(self, man, folder):
        self.name, self.version = str(man["name"])[:60], str(man.get("version") or "")[:40]
        self.short, self.program, self.stays = self.name, os.path.abspath(folder / man["program"]), man.get("serve") is True  # an absolute program stays as it is
        self.args, self.can, self.fields = [str(a) for a in man.get("args") or []], set(man["can"]), set(man["fields"])
        self.max_nodes, self.per_node, self.files = int(man.get("max_nodes") or 0), float(man.get("bytes_per_node") or 40e3), []  # files: what the deck is made of (refusal)
        self.words, self.per_node_by = set(), {str(w): (float(b), float(g)) for w, (b, g) in (man.get("bytes_per_node_by") or {}).items()}
        self.gpu_cmd, self.folder = man.get("gpu_cmd", man.get("gpu")), folder
        self.gpu_env = {when: {str(k): str(v) for k, v in (man.get("gpu_env") or {}).get(when, {}).items()} for when in ("always", "nlgeom", "force", "min_dof")}  # its own switches by size (Gpu.env)
        self.title = f"{self.name} {self.version}".strip()
        self.why = f"{self.title} is installed and can run this model"

    def memory(self, nodes):  # as CalculiX.memory: the heaviest word of the deck counts, and a number per node that grows with the model from 50,000 nodes on
        by = [b * max(nodes / 50e3, 1) ** g for w, (b, g) in self.per_node_by.items() if w == "any" or w in self.words]
        return nodes * max(by, default=self.per_node)

    def refusal(self, deck, nodes, must):  # why this model does not go to it, or None
        if self.max_nodes and nodes > self.max_nodes: return f"{self.name} takes at most {self.max_nodes:,} nodes and this mesh has {nodes:,}"
        self.files = []
        try: self.words = deck_words(deck, self.files)
        except ValueError as e: return str(e)
        if miss := self.words - self.can: return f"{self.name} cannot run: {in_words(miss)}"
        if miss := [f for f in must if f not in self.fields]: return f"{self.name} does not give: {', '.join(f.replace('_', ' ') for f in miss)}"

    def _alive(self): s = self.slot; return s["p"] is not None and s["cmd"] == [self.program, *self.args, "--serve"] and s["p"].poll() is None

    def start(self):  # a warm process calls this early: the program (manifest "serve") then runs and waits for jobs. False when it does not
        if not self.stays: return False
        if self._alive(): return True
        stop(self.slot); cmd = [self.program, *self.args, "--serve"]
        try: p, said = resident(cmd, self.err_log, env=self.env(int(float(os.environ.get("RATCHET_CORES") or 0)) or os.cpu_count()), **oskit.new_group(first=True))
        except OSError: return False
        self.slot.update(p=p, cmd=cmd, said=said, job=None); return True

    def serve(self, cmd, d, out=None):  # the job that prepare() wrote in d, given to the program that stays alive: a Served, whose lines also go to the file `out`, or None when it needs a process of its own (no "serve" in the manifest, busy, not started)
        with _LOCK:
            if (self.slot["job"] and self.slot["job"].returncode is None) or not self.start(): return None
            files = [os.path.join(d, cmd[-1]), *self.files]; data = [oskit.read(f) for f in files]
            self.slot["job"] = job = Served(cmd, out, self.slot); send(self.slot["p"], {"dir": os.path.abspath(d), "job": cmd[-1], "files": [os.path.relpath(f, d).replace(os.sep, "/") for f in files], "sizes": [len(b) for b in data]}, *data); return job

    def prepare(self, d, job):
        for f in (RESULT, RESULT + ".tmp"): _remove(d, f)
        oskit.write(os.path.join(d, "job.json"), json.dumps({"format": FORMAT, **job, "result": RESULT, "words": sorted(self.words), "want": [f for f in job["want"] if f in self.fields]}, indent=1))
        return [self.program, *self.args, "--job", "job.json"]

    def env(self, threads): return dict(os.environ, **({"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", str(threads))} if contract.cores() < (os.cpu_count() or 1) else {}))  # fewer cores than the machine has: the program is told too

    def _said(self, text, key): return [l.strip()[len(key) + 1:].strip() for l in text.splitlines() if l.strip().startswith(key + " ")]

    def progress(self, text, d=None):
        last = (self._said(text, "@progress") or ["0"])[-1].split(None, 1)
        try: return min(max(float(last[0]) / 100, 0.0), 1.0), last[1] if len(last) > 1 else None
        except ValueError: return 0.0, None

    def where(self, d, text):
        f, words = self.progress(text)
        return f"{100 * f:.0f}%" + (f", {words}" if words else "") if f or words else ""

    def done(self, text):  # the run is over: what its JSON says of the processor that solved it
        r = run_json(text); mb = r.get("device_mb"); dev = (r.get("mem") or {}).get("device") if isinstance(r.get("mem"), dict) else None
        dev = dev if isinstance(dev, dict) else {}; mb = dev.get("peak_mb") if mb is None else mb
        if r.get("backend") in ("cpu", "ocl"): self.backend = r["backend"]
        self.spared = dev.get("used") is False  # the GPU program took the CPU for this model: it is too small, or nothing in it runs on the card
        if self.backend == "ocl" and (self.spared or "mem" in r and not dev and mb is None): self.backend = "cpu"  # no device in its report: it found no usable GPU and went on without one
        self.device_mb = round(float(mb), 1) if self.backend == "ocl" and isinstance(mb, (int, float)) and not isinstance(mb, bool) and math.isfinite(mb) and mb > 0 else None

    def problem(self, code, text, d, job, nodes, refs, modes, shape_refs=()):
        """Why the finished run gives no result the app can use, in one sentence, or None when job.res is good."""
        said = (self._said(text, "@reason") or [""])[-1][:300]
        tail = f": {said}" if said else ""
        if code == 3: return f"{self.name} refused this model{tail}"
        if code < 0 or code >= 0xC0000000: return f"{self.name} crashed (code {hex(code) if code > 0 else code}){tail}"
        if code: return f"{self.name} failed (exit code {code}){tail}"
        try: bad = opened(os.path.join(d, RESULT)).problem(job["must"], nodes, refs, job["steps"], modes, job.get("times", 0), shape_refs, job.get("analysis") in MODE_STRESS)
        except (OSError, ValueError) as e: bad = "there is no result file" if isinstance(e, FileNotFoundError) else str(e)
        return bad and f"the result of {self.name} is not usable: {bad}"


# --- its GPU program ---------------------------------------------------------------------------------------------------------------
GPU_MIN_DOF, GPU_REST_S = {"static": 2_500_000, "frequency": 600_000, "buckle": 1_000_000, "heat": 2_500_000, "nlgeom": 900_000}, 600  # by kind of analysis (gpu_kind): below this many unknowns a new process solves sooner on the CPU (starting OpenCL takes 0.7 s), the same limits as in fastsolve/src/gpu_size.hpp; how long a GPU program that failed is left alone
GPU_FAST = {"static", "steps", "rigid_body", "equation"}  # the linear static decks whose equations the GPU program solves on the device; it takes every other one through the code of the CPU program
GPU_LINEAR = GPU_FAST | {"materials", "centrif", "grav", "boundary_value", "tie", "transform", "spring", "element_spring1", "element_spring2", "element_springa",
                         "orientation", "elastic_ortho", "elastic_engineering_constants", "elastic_aniso"}  # what RATCHET_GPU=force gives it too
GPU_WORDS = {  # the other analyses: the words that were compared with the CPU. A deck with any other word (contact, yielding, thermal expansion, shells, motion over time) stays on the CPU, also with force
    "frequency": {"frequency", "static", "steps", "perturbation", "centrif", "materials"},  # no nlgeom: after such a preload the general solver takes the modes, on the CPU
    "buckle": {"buckle", "buckle_preload", "static", "steps", "perturbation", "equation", "materials"},
    "heat": {"heat_transfer", "heat_transfer_steady", "conductivity", "specific_heat", "film", "dflux", "boundary_value", "initial_conditions", "amplitude", "time_points", "steps", "materials"},
    "nlgeom": {"nlgeom", "static", "steps", "hyperelastic", "spring", "element_spring1", "element_spring2", "element_springa"}}
_REST = {"until": 0.0, "why": None}  # the GPU program failed in this process: until when it is not asked, and why


def run_json(text):  # the report an external solver may print among its lines: the last JSON object that names its backend or its memory, {} when there is none
    for m in reversed(list(re.finditer(r"^\{", text, re.M))):
        try: r = json.JSONDecoder().raw_decode(text, m.start())[0]
        except ValueError: continue
        if "backend" in r or isinstance(r.get("mem"), dict): return r
    return {}


def gpu_mode():  # RATCHET_GPU; when it is not set, the switch on the Settings page: on is "auto". A word it does not know is "off"
    m = (os.environ.get("RATCHET_GPU") or ("auto" if settings.value("gpu")[0] else "off")).strip().lower()
    return m if m in ("auto", "force") else "off"


def gpu_kind(words):  # the analysis of a deck, a key of GPU_MIN_DOF. The first that fits: modes and buckling may have static steps before them
    return next((k for k, w in (("frequency", {"frequency"}), ("buckle", {"buckle"}), ("heat", {"heat_transfer", "heat_transfer_steady"}), ("nlgeom", {"nlgeom", "hyperelastic"})) if w & words), "static")


def gpu_min_set():  # RATCHET_GPU_MIN_DOF, or None when it is not set or no number
    try: return max(0, int(float(os.environ.get("RATCHET_GPU_MIN_DOF") or "")))
    except (ValueError, OverflowError): return None


def gpu_min_dof(kind="static"): return GPU_MIN_DOF[kind] if (n := gpu_min_set()) is None else n


class Gpu(External):
    """The GPU program of an external solver: the same calls and files. cpu: the External that solves the deck when this one does not."""
    slot, err_log = _G, "solver-gpu.log"

    def __init__(self, cpu, program, args):
        self.__dict__.update(cpu.__dict__); self.cpu, self.program, self.args, self.backend, self.slow = cpu, program, args, "ocl", 0  # slow: the seconds after which it was stopped

    def prepare(self, d, job):
        cmd = super().prepare(d, job); return cmd if any(a == "--backend" or a.startswith("--backend=") for a in self.args) else [*cmd[:-2], "--backend", "ocl", *cmd[-2:]]

    def env(self, threads):  # the GPU program has limits of its own by size: they follow the app's. What the user set stays
        own, force = {}, gpu_mode() == "force"; tell = lambda when, n: own.update({k: v.replace("{min_dof}", str(n)).replace("{cache}", str(contract.data_home() / "gpu-cache")) for k, v in self.gpu_env[when].items()})
        tell("always", 0)  # where it keeps the kernels that the driver built: not in the folder of the app
        if self.stays or gpu_kind(self.words) == "nlgeom": tell("nlgeom", 0 if force else gpu_min_dof("nlgeom"))  # a process for one deck does not start this solver for nothing
        if force: tell("force", 0)
        elif (n := gpu_min_set()) is not None: tell("min_dof", n)
        return {**own, **super().env(threads)}

    def warm(self): j = self.slot["job"]; return self._alive() and j is not None and j.returncode == 0  # it is alive, has solved on the GPU and is free

    def limit(self, nodes, left):  # seconds it may take, far above what it needs, and never more than half of the run's time, which the CPU may need
        return min(120 + 60e-6 * 3 * nodes, max(left / 2, 1))

    def problem(self, *a, **k):
        return f"{self.name} did not finish on the GPU in {self.slow:.0f} s" if self.slow else super().problem(*a, **k)

    def done(self, text):
        super().done(text)
        if self.backend == "cpu" and not self.spared: self.gpu_note = f"{self.name} found no usable GPU and solved on the processor"; self.rest(self.gpu_note)

    def rest(self, why): _REST.update(until=time.monotonic() + GPU_REST_S, why=why)

    def fell(self, why, d=None):  # it gave no result: (the solver that takes the deck now, the sentence for the log)
        note = f"the GPU did not solve this ({why}), so the processor does"; self.rest(note); self.cpu.gpu_note = note
        if d:
            try: os.replace(os.path.join(d, self.log), os.path.join(d, "external-gpu.log"))  # what it said, kept beside the log of the next one
            except OSError: pass
        return self.cpu, note


def runs(p): return os.path.isfile(p) and (os.name == "nt" or os.access(p, os.X_OK))


def gpu_of(s):
    """(the GPU program of the external solver s, None), or (None, why there is none; None when nothing was set up)."""
    c = s.gpu_cmd
    if c is False: return None, None
    if c is None or c is True:  # beside its program
        base = re.sub(r"\.exe$", "", s.program, flags=re.I) if os.name == "nt" else s.program; near = [base + "_ocl" + e for e in ((".exe", "") if os.name == "nt" else ("",))]
        p = next((f for f in near if runs(f)), None); return (Gpu(s, p, s.args), None) if p else (None, None)
    c = [c] if isinstance(c, str) else c
    if not isinstance(c, list) or not c or not all(isinstance(x, str) and x for x in c): return None, f"gpu_cmd in the manifest of {s.name} is not a program"
    p = os.path.abspath(s.folder / c[0])
    if not os.path.isfile(p) and not re.search(r"[/\\]", c[0]): p = os.path.abspath(shutil.which(c[0]) or p)  # a bare name: beside the manifest, else on PATH
    return (Gpu(s, p, c[1:]), None) if runs(p) else (None, f"the GPU program of {s.name} " + ("may not be run (it is not executable)" if os.path.isfile(p) else "is missing"))


def routed(s, nodes):  # the external solver s, or its GPU program where that is the faster one for this deck (s.words: refusal)
    mode, kind = gpu_mode(), gpu_kind(s.words)
    if mode == "off" or not s.words <= (GPU_WORDS.get(kind) or (GPU_LINEAR if mode == "force" else GPU_FAST)): return s
    g, s.gpu_note = gpu_of(s)
    if g is None: return s
    if mode == "auto" and (1 if kind == "heat" else 3) * nodes < gpu_min_dof(kind) and not g.warm(): return s
    if time.monotonic() < _REST["until"]: s.gpu_note = _REST["why"]; return s
    return g


def info(solver):  # the `solver` block of level.json and results.json; the last three only where they are known
    return {"ran": solver.ran, "name": solver.name, "version": solver.version or None, "why": solver.why,
            **{k: v for k in ("backend", "device_mb", "gpu_note") if (v := getattr(solver, k, None)) is not None}}


def made_by(lv):  # one sentence for the user: which programs made the numbers of this level (its level.json), and why when the free one took over. None where no external program is in use
    s, m = lv.get("solver") or {}, lv.get("mesher") or {}
    if not m and s.get("why") in (None, NONE, OFF): return None
    why = [b["why"] for b in (m, s) if b and b["ran"] != "external" and b["why"] not in (NONE, OFF)]
    return f"Meshed by {m.get('name') or 'Gmsh'} and solved by {s.get('name') or 'CalculiX'}" + (": " + "; ".join(why) if why else "") + "."


NONE, OFF = "no external solver is installed", "the external solver is switched off"  # the two reasons for CalculiX that a run does not log


NATIVE = Path(__file__).resolve().parent / "native"  # the Ratchet Solver and the Ratchet Mesher, as the installer and `pixi run native` put them there


def installed(what, var, file, newest, none, off, made):
    """(the external solver or mesher that a manifest names, None) or (None, why there is none). var: the environment variable with its path, or "off"; without it the solver folder (a build of the user's own) is looked at first, then NATIVE. newest: the manifest format this app knows."""
    v = os.environ.get(var) or ""
    if v.lower() == "off": return None, off
    own = Path(os.environ.get("RATCHET_SOLVER_DIR") or contract.data_home() / "solver") / file
    p = Path(v) if v else own if own.exists() else NATIVE / file
    try: man = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError: return None, none
    except (OSError, ValueError): return None, f"the manifest of the external {what} cannot be read"
    if isinstance(man, dict) and isinstance(man.get("format"), int) and man["format"] > newest: return None, f"the external {what} is made for a newer version of this app"
    try: x = made(man, p.parent)
    except (KeyError, TypeError, ValueError, AttributeError): return None, f"the manifest of the external {what} is not complete"
    x.built_in = p.parent == NATIVE
    return (x, None) if os.path.isfile(x.program) else (None, f"the program of {x.name} is missing")


def external():
    """(the installed external solver, None) or (None, why there is none)."""
    return installed("solver", "RATCHET_EXTERNAL_SOLVER", "external.json", FORMAT, NONE, OFF, External)


def choose(deck, nodes, must):  # the solver for one deck; its `why` says how it was picked
    s, why = external()
    if s and not (why := s.refusal(deck, nodes, must)): return routed(s, nodes)
    return CalculiX(why)


def clear(d):  # what an earlier solve left in fea/<tag>
    close(d); tidy(d)
    for f in RUN_FILES: _remove(d, f)


def _remove(d, f):
    try: os.remove(os.path.join(d, f))
    except FileNotFoundError: pass


# --- CalculiX's own output ---------------------------------------------------------------------------------------------------------
def ccx_progress(sta):  # the newest row of CalculiX's job.sta ("STEP INC ATT ITRS TOT TIME STEP TIME INC TIME") in words, or ''
    try: rows = [r.split() for r in open(sta, errors="replace", encoding="utf-8").read().splitlines() if re.match(r"\s*\d+\s+\d+\s+\d+", r)]
    except OSError: return ""
    if not rows or len(rows[-1]) < 6: return ""
    st, inc, stt = rows[-1][0], rows[-1][1], rows[-1][5]
    try: f_ = float(stt)
    except ValueError: return f"step {st}, increment {inc}"
    return f"step {st}, increment {inc}" + (f", {100 * f_:.0f}% of the step" if 0 <= f_ <= 1 else f", step time {f_:g}")


def ccx_share(d):
    """(share done, words) of a CalculiX solve that iterates (contact, yielding, large movement), or None for one that solves once: the load reached (job.sta), and a little for
    each iteration since (job.cvg), so that the number moves while an increment is being found."""
    def rows(name, n):
        try: L = [r.split() for r in oskit.read(os.path.join(d, name)).decode("utf-8", "replace").splitlines()]
        except OSError: return []
        return [r for r in L if len(r) >= n and all(x.isdigit() for x in r[:4])]
    tries = rows("job.cvg", 5)
    if len(tries) < 2: return None
    try: steps = max(1, len(re.findall(rb"^\*STEP", oskit.read(os.path.join(d, "job.inp")), re.M | re.I)))
    except OSError: return None
    done, at, inc = rows("job.sta", 6), 0.0, 0.0
    try:
        if done: at, inc = int(done[-1][0]) - 1 + min(float(done[-1][5]), 1.0), min(float(done[-1][6]) if len(done[-1]) > 6 else 0.1, 1.0)
        last = (int(done[-1][0]), int(done[-1][1])) if done else (0, 0)
    except ValueError: return None
    since = sum((int(r[0]), int(r[1])) > last for r in tries)
    at = min(at + 0.8 * (inc or 0.2) * (1 - 0.9 ** since), steps)
    return min(at / steps, 1.0), f"{100 * at / steps:.0f} % of the load"


def ccx_errors(txt, limit=600):  # extract CalculiX *ERROR multi-line blocks and convergence failure lines from ccx output
    out, cur, ind = [], [], None
    for l in txt.splitlines():
        s = l.strip(); sp = len(l) - len(l.lstrip())
        if cur and s and sp >= ind and not s.startswith("*") and not re.match(r"(STEP|Job|Using|increment|iteration)\b|.*(no convergence|diverge|too many)", s): cur.append(s); continue  # CalculiX C errors indent continuations like the *ERROR line, Fortran ones deeper
        if cur: out.append(" ".join(cur)); cur, ind = [], None
        if s.startswith("*ERROR"): cur, ind = [s], sp
        elif any(w in l for w in ("ERROR", "no convergence", "diverge", "too many")): out.append(s)
    if cur: out.append(" ".join(cur))
    return " | ".join(dict.fromkeys(out))[:limit]


def ccx_untied(txt):  # unique slave node ids from CalculiX '*WARNING in gentiedmpc: no tied MPC' blocks; "DOF n of node N is not active" (that dof is held by an SPC, the node is still tied in the others) is not an untied node
    txt = re.sub(r"DOF\s+\d+\s+of node\s+\d+\s+is not active", "", txt)
    return sorted({int(m) for m in re.findall(r"\*WARNING in gentiedmpc:[^\n]*?(?:\n[^\n*]*)?\bnode\s+(\d+)", txt)})


def dat_table(path, head, col):  # column `col` of each row under `head` in job.dat whose first token is the mode number
    out, on = [], False
    for l in open(path, encoding="utf-8"):
        if head in l: on = True; continue
        x = l.split()
        if on and x and x[0].isdigit(): out.append(float(x[col]))
        elif on and out and x: break
    return out


# --- the external solver's result file ---------------------------------------------------------------------------------------------
_OPEN = {}  # {path: (stamp, Results)}


def opened(path):
    """The Results of this file, read once for everyone who wants a part of it, until close()."""
    p = os.path.abspath(path); s = os.stat(p); k = s.st_mtime_ns, s.st_size, s.st_ino; r = _OPEN.get(p)
    if r is None or r[0] != k: _OPEN[p] = r = k, Results(p)
    return r[1]


def close(d): _OPEN.pop(os.path.abspath(os.path.join(d, RESULT)), None)  # the results of the run in the folder d are read


def rising(ids):
    if not (ids[1:] < ids[:-1]).any(): return ids, None
    o = np.argsort(ids, kind="stable"); return ids[o], o


class Results:
    """job.res. rows(name, step, index) -> (node numbers sorted, values (n, ncomp)) or None. A table is read from the file when it is asked for; the last ones stay in memory up to HELD bytes."""
    HELD = 16 << 20

    def __init__(self, path):
        self.path = path; self.rec = {}  # (name, step, index): [value, [((where the node numbers stand) or None: those of the mesh, or (): none, where the rows stand), ...]]; a contact field over time has (pair, time) as its index
        with open(path, "rb") as f:
            end = os.fstat(f.fileno()).st_size; h = f.read(24); at = 24
            if len(h) < 24 or h[:8] != b"SOLVRES1": raise ValueError("the result file is not in the agreed format")
            _, ver, _, n = struct.unpack("<8sIIQ", h)
            if ver != 1: raise ValueError(f"the result file has version {ver}, this app reads version 1")

            def place(kind, *shape):  # (kind, shape, first byte) of the table that comes next
                nonlocal at
                p = kind, shape, at; at += math.prod(shape) * int(kind[2])
                if at > end: raise ValueError("the result file is cut off")
                return p

            self.nodes = self._read(place("<i8", n))
            while True:
                f.seek(at); h = f.read(40); at += 40
                if len(h) < 40: raise ValueError("the result file is cut off")
                nl, step, index, nc, where, size, value, count = struct.unpack("<IIIIIIdQ", h)
                if at + nl > end: raise ValueError("the result file is cut off")
                name = f.read(nl).decode("ascii", "replace"); at += nl
                if name == "end": break
                if where not in (0, 1, 2) or size not in (4, 8) or (where == 0 and count != n) or not re.fullmatch(r"\w+", name): raise ValueError("the result file has a wrong record")
                ids = place("<i8", count) if where == 1 else None if where == 0 else ()
                self.rec.setdefault((name, step, (index, value) if value and name in CONTACT else index), [value, []])[1].append((ids, place(f"<f{size}", count, nc)))
        self.steps = max([s for _, s, _ in self.rec] or [0]); self.got, self.held = {}, 0; self.rising = None  # (the nodes in rising order, their places in the file or None where they stand so): sorted once, not for each record

    def _read(self, p):
        a = np.fromfile(self.path, p[0], math.prod(p[1]), offset=p[2])
        if a.size != math.prod(p[1]): raise ValueError("the result file is cut off")
        return a.reshape(p[1])

    def rows(self, name, step=0, index=0):  # read only: the next caller gets the same arrays. The values are of the kind the file has, mostly single precision
        k = (name, step, index); parts = self.rec.get(k, [0, []])[1]
        if not parts: return None
        if k not in self.got:
            P = [(self.nodes if i is None else self._read(i) if i else None, self._read(v)) for i, v in parts]; ids, v = P[0] if len(P) == 1 else map(np.concatenate, zip(*P))
            if ids is self.nodes: self.rising = self.rising or rising(ids); ids, o = self.rising
            else: ids, o = rising(ids)
            self.got[k] = r = ids, v if o is None else v.take(o, 0); self.held += v.nbytes
            while self.held > self.HELD and self.got: self.held -= self.got.pop(next(iter(self.got)))[1].nbytes
            return r
        return self.got[k]

    def table(self, name, step=0):  # a record without nodes
        r = self.rec.get((name, step, 0)); return r and self._read(r[1][0][1]).astype(float)

    def series(self, name):  # [(value, rows [node, ...] of the element nodes)] of every step, mode or time, in order
        out = []
        for key in sorted(k for k in self.rec if k[0] == name):
            ids, v = self.rows(*key)
            if len(self.nodes) and len(ids) != len(self.nodes): keep = np.isin(ids, self.nodes); ids, v = ids[keep], v[keep]  # without the reference nodes, as in CalculiX's file
            out.append((self.rec[key][0], np.column_stack([ids, v])))
        return out

    def at(self, name, nodes, step=0, index=0):  # the values at these nodes, 0 where the file has no row
        r, out = self.rows(name, step, index), None
        if r is None: return None
        ids, v = r; nodes = np.asarray(nodes, np.int64); out = np.zeros((len(nodes), v.shape[1]))
        if len(ids): k = np.minimum(arrays.places(ids)(nodes), len(ids) - 1); hit = ids[k] == nodes; out[hit] = v[k[hit]]
        return out

    def problem(self, must, nodes, refs, steps, modes, times=0, shape_refs=(), mode_stress=False):  # why the engine cannot use this file, or None. nodes: the mesh nodes; refs: reference nodes whose displacement is read too; modes: how many modes were asked for, 0 for a run with static steps only; they belong to the last step, and static steps come before it; times: how many result times the last step of a run over time has, else 0; shape_refs: reference nodes whose mode shape is read; mode_stress: the modes have stress too
        nodes = np.asarray(nodes, np.int64); moved, whole = 0.0, {}  # whole: the node lists that were found complete, by what they were compared with
        for f in must:
            what = f.replace("_", " ")
            if f in TABLES:
                t = self.table(f)
                if t is None or len(t) < modes: return f"it has {0 if t is None else len(t)} of {modes} modes"
                if not np.isfinite(t).all(): return f"the {what} are not finite"
                continue
            full = f in ("displacement", "stress", "stress_sides", "judged_stress", "mode_shape", "temperature")  # a row for every mesh node; the others may leave out rows that are 0
            rows = np.concatenate([nodes, np.asarray({"displacement": refs, "mode_shape": shape_refs}.get(f, ()), np.int64)])
            per = [(steps, i) for i in range(1, modes + 1)] if f == "mode_shape" or f == "stress" and mode_stress else []
            for step, index in per + ([(steps, i) for i in range(1, times + 1)] if times else [(s, 0) for s in range(1, steps + (not modes)) if f != "mode_shape"]):
                if f in CONTACT: got = [self.rows(*k) for k in self.rec if k[:2] == (f, step) and (not times or isinstance(k[2], tuple) and k[2][1] == self.time(step, index))]
                else: got = [r for r in [self.rows(f, step, index)] if r is not None]
                if not got: return f"it has no {what} for " + (f"result time {index}" if times else f"mode {index}" if index else f"step {step}")
                for ids, v in got:
                    if not np.isfinite(v).all(): return f"the {what} is not finite"
                    if f == "stress_sides": ids = np.unique(ids)  # a node on a fold has several rows
                    if full and (k := (id(ids), f if len(rows) > len(nodes) else "")) not in whole:
                        if not len(ids) or (ids[np.minimum(arrays.places(ids)(rows), len(ids) - 1)] != rows).any(): return f"it has no {what} for some nodes"
                        whole[k] = ids
                    if f == "displacement": moved = max(moved, float(np.abs(v).max()))
        if "displacement" in must and moved == 0 and "temperature" not in must: return "the displacements are all zero"

    def time(self, step, index):  # in s, of a result time
        return next((self.rec[k][0] for f in ("displacement", "temperature") if (k := (f, step, index)) in self.rec), None)

    def prints(self, items, sets):
        """The tables that connections.read_dat finds in CalculiX's job.dat, made from the nodal fields: node sets of the deck, contact pairs."""
        out, put = {}, lambda key, at, v: out.setdefault(key, []).append((float(at), v))
        pairs = [it for it in items if it["type"] == "contact"]
        times = sorted({k[1:] for k in self.rec if k[0] in ("displacement", "temperature") and k[2]})  # of a run over time: each table carries its time, as in CalculiX's file
        for step, index, at in [(*k, self.time(*k)) for k in times] or [(s, 0, s) for s in range(1, self.steps + 1)]:
            for name, ids in sets.items():
                if name.startswith("SKIN_"): continue  # the whole outside of a body, for the moment of its contact: here "pair" below gives that
                for kind, field in (("forces", "reactions"), ("displacements", "displacement")):
                    if (v := self.at(field, ids, step, index)) is not None: put((kind, name.upper()), at, dict(zip(map(int, ids), v.tolist())))
            press = {}
            for i, it in enumerate(pairs, 1):
                pair = (i, at) if index else i
                if (r := self.rows("contact_pressure", step, pair)) is not None:
                    own = dict(zip(r[0].tolist(), r[1].tolist())); put(("cstr", it["surf"].upper()), at, own)  # by itself, for connections.press_of
                    for n, v in own.items():  # and all pairs in one table, for the picture: a node in two pairs shows the larger pressure
                        if n not in press or v[0] > press[n][0]: press[n] = v
                if (r := self.rows("contact_force", step, pair)) is None: continue
                f = r[1].astype(float); F = f.sum(0); n = np.asarray(it["n_out"], float); Fn = float(F @ n)  # on the slave body
                put(("section", it["surf"].upper()), at, [F.tolist(), [], [], [float(np.sum(it["A"])), Fn, float(np.linalg.norm(F - Fn * n))]])
                put(("pair", it["surf"].upper()), at, dict(zip(r[0].tolist(), f.tolist())))
                if it.get("fb"): put(("total", f"BODY_{it['fb']}".upper()), at, [(-F if it["fb"] == it["sb"] else F).tolist()])  # the balance of a body without other contacts: minus the contact force on it
            if press: put(("cstr", ""), at, press)
        return out


# --- results of either solver ------------------------------------------------------------------------------------------------------
def solved(d):  # is there a result in fea/<tag>
    return any(os.path.exists(os.path.join(d, f)) for f in (RESULT, FRD))


def _lay_over(B, p):  # the stress and plastic strain from the integration points (nonlinear.points_read) in place of the extrapolated ones; steps before the first yielding material ran have none
    with np.load(p) as z: ids, on, S, P = (z[k] for k in ("ids", "on", "stress", "strain"))
    for key, at, new in (("STRESS", on, S), ("PE", ids, P[..., None])):
        t = B.get(key) or []
        for i in range(-min(len(t), len(new)), 0):
            b = np.array(t[i], float); o = np.argsort(b[:, 0]); r = o[np.searchsorted(b[o, 0], at)]; b[r, 1:1 + new.shape[-1]] = new[i]; t[i] = b


def has(d, field):  # is the field in job.res of the folder d
    try: return any(k[0] == field for k in opened(os.path.join(d, RESULT)).rec)
    except (OSError, ValueError): return False


def one_side(b, used=None, judge=None):
    """Rows [node, bottom 6, top 6] of a sheet -> [node, 6], the side that counts: with the larger von Mises stress, or the larger judge (strength.side, for
    the nodes `used`); the bottom when they are within 1 %. A node on a fold has a row for each direction of the sheet there: the largest of them."""
    from viz import mises
    i = np.searchsorted(used, b[:, 0].astype(np.int64)) if judge else None; q0, q1 = ((judge(s, i) if judge else mises(s)) for s in (b[:, 1:7], b[:, 7:13]))
    up = q1 > 1.01 * q0; o = np.lexsort((-np.where(up, q1, q0), b[:, 0])); o = o[np.r_[True, np.diff(b[o, 0]) != 0]] if len(o) else o
    return np.column_stack([b[o, 0], np.where(up[o, None], b[o, 7:13], b[o, 1:7])])


def result_blocks(d, shell=None, values=False, setup=None):
    """{"DISP": [...], "STRESS": [...]} of the run in fea/<tag> (the folder d): rows [node, values...], one array per step or mode, as
    viz.read_frd gives them. shell: (node ids, xyz, strength.side or None) of a shell mesh, whose CalculiX results sit on expanded nodes (viz.shell_blocks).
    setup: also its combinations of load cases, behind the solved ones. values=True: also the frequency or factor of each block (a CalculiX buckle file starts with its preload block, factor 0)."""
    import viz, combine  # not at the top: viz.py reads its results through this module
    if os.path.exists(p := os.path.join(d, RESULT)):
        r = opened(p); u = r.series("displacement") + r.series("mode_shape")  # static steps come first
        B, fac = {"DISP": [b for _, b in u], "STRESS": [b for _, b in r.series("judged_stress") or r.series("stress_sides") or r.series("stress")]}, [v for v, _ in u]
        if t := r.series("temperature"): B.update(NDTEMP=[b for _, b in t], FLUX=[np.column_stack([b[:, 0], r.at("heat_flux", b[:, 0], *k[1:])]) for k, (_, b) in zip(sorted(k for k in r.rec if k[0] == "temperature"), t) if ("heat_flux", *k[1:]) in r.rec])  # rows that are 0 may be left out
        for k, f in (("TOSTRAIN", "strain"), ("PE", "plastic_strain"), ("VELO", "velocity")):
            if t := (r.series("judged_plastic_strain") if k == "PE" else None) or r.series(f): B[k] = [b for _, b in t]
        if setup: combine.blocks(setup, B)  # before a sheet keeps one side only
        B["STRESS"] = [one_side(b, *(shell[::2] if shell else ())) if b.shape[1] == 13 else b for b in B["STRESS"]]
    else:
        p = os.path.join(d, FRD); B, fac = viz.read_frd(p, with_100cl=True) if values else (viz.read_frd(p), None)
        if os.path.exists(j := os.path.join(d, JUDGED)): _lay_over(B, j)
        if setup: combine.blocks(setup, B)  # before a shell keeps one side only
        if shell and (B.get("DISP") or B.get("STRESS")): B["STRESS"], B["DISP"] = viz.shell_blocks(p, B.get("STRESS", []), B.get("DISP", []), *shell)
    return (B, fac) if values else B


def eigenvalues(d, analysis):  # natural frequencies in Hz (modal) or buckling factors of the run in fea/<tag>, in the order of its modes
    if os.path.exists(p := os.path.join(d, RESULT)): return opened(p).table("eigenvalues")[:, 0].tolist()
    return dat_table(os.path.join(d, DAT), *(("B U C K L I N G", 1) if analysis == "buckle" else ("E I G E N V A L U E", -2)))  # Hz is the last number but one, also in the table CalculiX writes with friction (it has no eigenvalue column)


def buckle_card(n):  # the line under *BUCKLE when n factors are wanted: how many, and how exact
    """At its own accuracy (0.01) CalculiX leaves out one of two close factors: a thin tube (radius 30, wall 0.6, length 60 mm) with 2.865, 2.866, 2.879, 2.879,
    2.912, 2.913 gave 2.865, 2.866, 2.879, 2.890, 2.913, 2.932. At 1e-4 all are there; 1e-8 or more vectors find the same ones and take longer.
    It also leaves out factors near the end of its list: a plate with 3.000, 4.729, 8.450 gave 4.727 when one was asked for. So a deck asks for
    more than the app shows, and the list is cut afterwards (lowest)."""
    return f"{max(2 * n, n + 5)}, 1e-4"


def lowest(factors, n):  # the places of the n factors to show (on the scale of the real load): the smallest in size, always with the lowest positive one, which is the verdict, in the order of the list
    at = sorted(range(len(factors)), key=lambda i: abs(factors[i]))[:n]; pos = [i for i, v in enumerate(factors) if v >= 0.01]
    if pos and at and (low := min(pos, key=lambda i: factors[i])) not in at: at[-1] = low
    return sorted(at)


def buckle_modes(d, su, shapes, factors):  # [(mode shape, factor at the real load)] the app shows of the run in fea/<tag>; shapes, factors: result_blocks(values=True). A static step that carries a preload comes first and is no mode, nor is a block with the factor 0
    p = os.path.join(d, "buckle_scale.json"); s = json.load(open(p, encoding="utf-8"))["scale"] if os.path.exists(p) else 1e-3  # the engine writes the loads x this
    m = [(u, v * s) for u, v in list(zip(shapes, factors))[1 if su.get("preload") else 0:] if v]
    return [m[i] for i in lowest([v for _, v in m], su["buckle"])]


def growth(d, modes):  # the imaginary part of each natural frequency in Hz: not 0 when a movement grows instead of swinging. [] when the solver does not say
    return [] if os.path.exists(os.path.join(d, RESULT)) else [abs(v) / 6.283185307 for v in dat_table(os.path.join(d, DAT), "E I G E N V A L U E", -1)[:modes]]


HEADS = {"participation": "P A R T I C I P A T I O N   F A C T O R S", "effective_mass": "E F F E C T I V E   M O D A L   M A S S"}
TABLES = ("eigenvalues", *HEADS)


def mode_table(d, name, modes):  # participation or effective_mass of the run in fea/<tag>: (modes, 6), along and about x, y, z; None when the solver left it out
    if os.path.exists(p := os.path.join(d, RESULT)): t = opened(p).table(name)
    else: t = np.array([dat_table(os.path.join(d, DAT), HEADS[name], k) for k in range(1, 7)]).T
    return None if t is None or len(t) < modes else np.asarray(t, float)[:modes, :6]


def increments(d):  # {deck step: {"increments", "iterations", "cutbacks", "load_factor"}} from an external solver's result in fea/<tag>, {} when it does not say; None: CalculiX ran
    if not os.path.exists(p := os.path.join(d, RESULT)): return None
    t = opened(p).table("increments")
    return {} if t is None else {k: {"increments": int(r[0]), "iterations": int(r[1]), "cutbacks": int(r[2]), "load_factor": round(min(float(r[3]), 1.0), 6)} for k, r in enumerate(t, 1)}


def mode_motion(d, name, ids, modes, step):  # the movement of the nodes ids (the deck's node set `name`) in each mode: (modes, nodes, 3); step: the number of the frequency step
    if os.path.exists(p := os.path.join(d, RESULT)): r = opened(p); out = [r.at("mode_shape", ids, step, k + 1) for k in range(modes)]
    else: out = [[t[int(n)] for n in ids] for _, t in prints(d).get(("displacements", name.upper()), [])[-modes:]]
    if len(out) < modes or any(x is None for x in out): raise RuntimeError(f"the movement of the load points is missing for {modes - sum(x is not None for x in out)} modes")
    return np.array(out, float)[..., :3]


def prints(d, items=(), sets=None):  # the printed tables of the run in fea/<tag> as connections.read_dat gives them. items: Connections.items; sets: the node sets that are looked up, {name: node ids}
    if os.path.exists(p := os.path.join(d, RESULT)): return opened(p).prints(items, sets or {})
    import connections
    return connections.read_dat(os.path.join(d, DAT))


def friction_path(text):  # what an external solver printed about friction close to its limit whose direction turned: [{"step": deck step from 1, "turn", "held"}], one for each step it holds for
    out = []
    for l in text.splitlines():
        if l.split()[:2] != ["@note", "friction_path"]: continue
        v = {k: float(x) for k, x in re.findall(r"(\w+)=([-+.\deE]+)(?=\s|$)", l) if k in ("step", "turn", "held")}; out.append({**v, "step": int(v.get("step", 0))})
    return out


def pressure_turns(text, note="pressure_turns"):  # an external solver says that its buckling factors count that a pressure turns with the wall; pressure_turns_unclear: that they could not
    return any(l.split() == ["@note", note] for l in text.splitlines())


def untied(d, text):  # slave nodes of a *TIE that found no master face
    if os.path.exists(p := os.path.join(d, RESULT)): r = opened(p).rows("untied_nodes"); return [] if r is None else r[0].tolist()
    return ccx_untied(text)


# --- one deck, many solves ---------------------------------------------------------------------------------------------------------
class Failed(Exception): pass  # an external solver gave no result; the message is the reason in one sentence


class Series:
    """The external solver keeps one deck in memory and solves it each time solve() is called, with a new stiffness factor per element (CONTRACT.md, "Series")."""
    FACTORS, FIELDS = "factors.f64", ["displacement", "element_energy"]

    def __init__(self, solver, d, nodes, elements, steps, threads, t0):  # t0: since when the run time limit counts (time.time())
        self.d, self.elements, self.steps, self.nodes, self.threads, self.t0 = d, elements, steps, nodes, threads, t0
        try: self._open(solver)
        except Failed as e:
            if not solver.cpu: raise
            self._open(solver.fell(str(e), d)[0])

    def _open(self, solver):
        d, nodes, steps, threads, t0 = self.d, self.nodes, self.steps, self.threads, self.t0; self.solver, self.said, self.late = solver, "", False
        cmd = solver.prepare(d, {"deck": "job.inp", "analysis": "static", "nodes": nodes, "steps": steps, "must": self.FIELDS, "want": [], "threads": threads, "factors": self.FACTORS})
        self.log = open(os.path.join(d, solver.log), "w", encoding="utf-8", errors="replace")
        try: self.proc = subprocess.Popen(cmd, cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", errors="replace", env=solver.env(threads))
        except OSError as e: self.log.close(); raise Failed(f"{solver.name} could not be started: {e.strerror or e}")
        self.timer = threading.Timer(max(1, t0 + contract.RUN_LIMIT_S - time.time()), self._stop); self.timer.daemon = True; self.timer.start()
        self._wait("@ready")

    def _stop(self): self.late = True; oskit.kill_tree(self.proc.pid)  # its children too: a solver that started helpers must not leave them running

    def _slow(self, s, lock, done):  # the GPU program had its time. done: this wait is over, by its answer or by this; whoever takes the lock first decides
        with lock:
            if done.is_set() or self.proc is None or self.proc.poll() is not None: return
            done.set(); self.solver.slow = s; oskit.kill_tree(self.proc.pid)

    def _wait(self, word):
        slow, lock, done = None, threading.Lock(), threading.Event()
        if self.solver.cpu: s = self.solver.limit(self.nodes, self.t0 + contract.RUN_LIMIT_S - time.time()); slow = threading.Timer(s, self._slow, [s, lock, done]); slow.daemon = True; slow.start()
        try:
            for l in self.proc.stdout:
                if l.strip() == word:
                    with lock:
                        if done.is_set(): break  # stopped just before its answer was read: no result
                        done.set(); return
                self.said += l; self.log.write(l)
        finally:
            with lock: done.set()
            if slow: slow.cancel()
        code = self.proc.wait(); self.close()
        if self.late: raise contract.RunLimitHit()
        raise Failed(self.solver.problem(code, self.said, self.d, {}, (), (), 0) if code or getattr(self.solver, "slow", 0) else f"{self.solver.name} ended before it gave a result")

    def solve(self, factors, **how):  # as _solve; when the GPU program fails, the processor solves this one and all that follow (self.solver)
        try: return self._solve(factors, **how)
        except Failed as e:
            if not self.solver.cpu: raise
            self._open(self.solver.fell(str(e), self.d)[0]); return self._solve(factors, **how)  # the new process holds no last solution: it solves this one converged

    def _solve(self, factors, *, cycles=0, tol=None, refresh=None, displacement=True):  # one factor per element, in the order of the deck -> the strain energy of each element, (steps, elements)
        # cycles: that many iterations from the last solution instead of a converged one; tol: the solver's tolerance for this solve; refresh: auto|ops|full|diag;
        # displacement False: the result may leave the displacements out (CONTRACT.md, "Series")
        np.asarray(factors, "<f8").tofile(os.path.join(self.d, self.FACTORS))
        opts = ([f"cycles={int(cycles)}"] if cycles else []) + ([f"tol={tol:g}"] if tol is not None else []) + ([f"refresh={refresh}"] if refresh else []) + ([] if displacement else ["disp=0"])
        try: self.proc.stdin.write(" ".join(["solve"] + opts) + "\n"); self.proc.stdin.flush()
        except OSError: pass  # it has ended: _wait says why
        self._wait("@done"); bad = f"the result of {self.solver.name} is not usable: "
        try: r = Results(os.path.join(self.d, RESULT))
        except (OSError, ValueError) as e: self.close(); raise Failed(bad + str(e))
        E = [r.table("element_energy", k) for k in range(1, self.steps + 1)]
        if any(e is None or e.shape != (self.elements, 1) or not np.isfinite(e).all() for e in E): self.close(); raise Failed(bad + "it has no strain energy for some elements")
        return np.array(E)[:, :, 0]

    def close(self):  # the end of its input ends the program
        self.timer.cancel()
        try: self.proc.stdin.close(); self.proc.wait(30)
        except (OSError, subprocess.TimeoutExpired): oskit.kill_tree(self.proc.pid); self.proc.wait()
        self.proc.stdout.close(); self.log.close()
