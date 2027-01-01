"""Size optimizer: setup.json "optimize" block -> coarse engine runs, a model of mass and margins that picks each next run, lightest feasible design, full confirm run.
Usage: python size.py <part_dir>   Exit: 0 confirmed, 1 nothing confirmed (or no sensitivity: part.py ignores the params), 2 tool failure, 5 invalid optimize block."""
import sys, os, json, subprocess, shutil, math
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np
import solvers
import contract, dims
from contract import splice_report

APP = os.path.dirname(os.path.abspath(__file__))
SKIP = {"part.step", "part.new.step", "part.step.new", "props.json", "params.json", "cad.key"}  # engine outputs and the file we write. cad/faces.json and cad/facemap.json are copied: a candidate has another geometry, and the engine carries the setup's face ids over to it or refuses the candidate (sync_faces)
COARSE_SHARE = 75  # percent of the job's progress for the coarse runs
RUNS_MAX, CONFIRM_MAX = 200, 10  # optimize.runs and optimize.confirm at most: each is a whole engine run
FLOOR = 1.025  # margin the search aims for: a fine run lands a few percent below the coarse one, and a failed confirm costs more than the mass; margins that scatter from run to run get more on top

# --- search: pure, evaluate(x) -> (mass, margins) or None (infeasible run); margins m >= 1 pass
SHAPES = [(s, l, v) for s in (0.05, 0.2, 0.8) for l in (0.6, 1.5, 4.0) for v in (1e-7, 3e-4)]  # what a result may look like over the sizes: height and reach of its bends, variance of its scatter
def cov(A, B, shapes):  # covariance of ln(result) between points, one matrix per shape: a plane (exact for a power law seen in ln(size)) plus smooth bends (Matern 5/2)
    A, B = A - 0.5, B - 0.5; P = A @ B.T; r = np.sqrt(5 * np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1) - 2 * P, 0)); P = 9 * (1 + P)
    return [P + s * s * (1 + r / l + (r / l) ** 2 / 3) * np.exp(-r / l) for s, l, _ in shapes]
def fit(W, Y):  # Gaussian process per column of Y with its most likely shape -> scatter of each column, f(V) = means, standard deviations without the scatter
    n = len(W); y0 = Y.mean(0); L = np.linalg.cholesky(np.stack(cov(W, W, SHAPES)) + np.array([v + 1e-9 for _, _, v in SHAPES])[:, None, None] * np.eye(n))
    Z = np.linalg.solve(L, np.broadcast_to(Y - y0, (len(L), *Y.shape))); h = ((Z ** 2).sum(1) / 2 + np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)[:, None]).argmin(0)
    use = sorted(set(h.tolist())); inv = [np.linalg.inv(L[i]).T for i in use]; noise = np.array([SHAPES[i][2] for i in h])
    def f(V):
        mu, var = np.empty((len(V), len(h))), np.empty((len(V), len(h))); prior = 9 * (1 + ((V - 0.5) ** 2).sum(1))
        for i, K, Li in zip(use, cov(V, W, [SHAPES[i] for i in use]), inv): A = K @ Li; c = h == i; mu[:, c] = A @ Z[i][:, c]; var[:, c] = np.maximum(prior + SHAPES[i][0] ** 2 - (A * A).sum(1), 0)[:, None]
        return mu + y0, np.sqrt(var)
    return np.sqrt(noise), f
def rank(U, mass, M, req, rng, grid=None, bad=None, ratio=None, z=1.0, pad=1.5):
    """Next point, and the ln of what it promises. z a number: least predicted mass with every margin z deviations above req. z None: the most expected saving over the
    best design so far times the chance that every margin holds. grid(C): the points of C moved to sizes one can buy, without those already ruled out.
    pad: how many deviations of the scatter to add. bad: points that gave no result, kept away from. ratio: hi / lo per size, above 1 where the size is seen in ln."""
    k = U.shape[1]; q = np.zeros(k) if ratio is None else np.array(ratio) - 1.0; lg = q > 0; q = np.where(lg, q, 1.0)
    warp, back = lambda C: np.where(lg, np.log1p(np.maximum(C * q, -0.99)) / np.log1p(q), C), lambda V: np.where(lg, np.expm1(V * np.log1p(q)) / q, V)
    W = warp(U); noise, f = fit(W, np.log(np.column_stack([mass, np.clip(M, 0.01, 100)]))); need = np.log(req) + pad * noise[1:]
    ok = (M >= (1 if z is None else req)).all(1); b = W[ok][mass[ok].argmin()] if ok.any() else W[M.min(1).argmax()]; sq = lambda V, T: ((V[:, None] - T) ** 2).sum(2).min(1)
    def value(V):
        mu, sd = f(V); g = mu[:, 1:] - need; out = 0
        if bad is not None and len(bad): d = sq(V, warp(bad)); out = np.log(d / (d + sq(V, W) + 1e-12) + 1e-9)  # nearer to a failed point than to a good one: unlikely to build
        if z is None and ok.any(): return out + np.log(np.maximum(np.log(mass[ok].min()) - mu[:, 0], 1e-9)) - np.logaddexp(0, -1.7 * g / np.hypot(sd, noise)[:, 1:]).sum(1)
        g = (g - (z or 0) * sd[:, 1:]).min(1); return out + np.where(g < 0, 10 * g - 20, -mu[:, 0])
    fix = lambda V: np.clip(V, 0, 1) if grid is None else warp(grid(back(np.clip(V, 0, 1))))
    near = lambda c, n: c + 10 ** rng.uniform(-3, -0.4, (n, 1)) * rng.standard_normal((n, k)) * (rng.random((n, k)) < rng.uniform(0.3, 1, (n, 1)))  # steps of every length, in some or all sizes
    C = fix(np.vstack([rng.random((400, k)), near(b, 200)]))
    if not len(C): return None, None
    a = value(C)
    for _ in range(3):  # refine: along the differences of the best points, and around them
        i = np.argsort(-a)[:40]; C, a = C[i], a[i]; r = rng.integers(len(C), size=(3, 200)); r[0] = r[0] * rng.random(200) ** 2
        N = fix(np.vstack([C[r[0]] + rng.uniform(0.2, 1, (200, 1)) * (C[r[1]] - C[r[2]]), near(C[r[0][:100]], 100)]))
        if len(N): C, a = np.vstack([C, N]), np.concatenate([a, value(N)])
    return back(C[a.argmax()]), a.max()
def propose(*a, **kw): return rank(*a, **kw)[0]  # the next point alone
def arrays(hist, lo, hi):  # hist [(x, result|None)] -> normalised points, mass, margins of the runs that produced a result
    g = [(x, r) for x, r in hist if r]
    return (np.array([(x - lo) / (hi - lo) for x, _ in g]), np.array([r[0] for _, r in g]), np.array([r[1] for _, r in g]))
def pick(hist, lo, hi, req, rng, snap=None, z=1.0, pad=1.5):  # propose from the runs so far, never a size already tried when sizes are fixed
    T = np.array([(x - lo) / (hi - lo) for x, _ in hist]); bad = T[[not r for _, r in hist]]; ratio = np.where((lo > 0) & (hi >= 1.5 * lo), hi / np.where(lo > 0, lo, 1), 1)
    return rank(*arrays(hist, lo, hi), req, rng, snap and (lambda C: untried(snap(C), T)), bad, ratio, z, pad)
def repick(hist, lo, hi, req, rng, snap=None): return pick(hist, lo, hi, req, rng, snap, 0.5, 0.0)[0]  # the next design to confirm: req already holds what the fine run took off, so only half a deviation on top
def search(evaluate, bounds, baseline, runs, seed=0, req=None, hist=None, snap=None):
    lo, hi = np.array(bounds, float).T; k = len(lo); rng = np.random.default_rng(seed); hist = [] if hist is None else hist
    def ev(u): x = lo + u * (hi - lo); hist.append((x, evaluate(x)))
    gap = lambda u: np.abs(np.array([(x - lo) / (hi - lo) for x, _ in hist]) - u).max(1).min()  # distance to the nearest point tried
    ev((np.array(baseline, float) - lo) / (hi - lo))  # the part as it is, never rounded
    n0 = first(k, runs) - 1; L = np.stack([(rng.permuted(np.tile(np.arange(n0), (30, 1)), axis=1) + rng.random((30, n0))) / n0 for _ in range(k)], 2) if n0 else np.empty((1, 0, k))  # 30 Latin hypercubes, of which the one with its points furthest apart
    A = np.concatenate([np.broadcast_to((hist[-1][0] - lo) / (hi - lo), (len(L), 1, k)), L], 1); L = L[(((A[:, :, None] - A[:, None]) ** 2).sum(3) + 9 * k * np.eye(n0 + 1)).min((1, 2)).argmax()]
    for u in (L if snap is None else snap(L)):
        if len(hist) < runs and gap(u) > 1e-6: ev(u)
    idle = 0
    while len(hist) < runs:
        good = [r for _, r in hist if r]; last = len(hist) == runs - 1
        if len(good) < 2:  # the CAD fails nearly everywhere: look elsewhere, for at most half of the runs
            u = rng.random((1, k)) if snap is None else untried(snap(rng.random((50, k))), [(x - lo) / (hi - lo) for x, _ in hist])
            if not len(u) or len(hist) >= max(k + 2, runs // 2): break
            ev(u[rng.integers(len(u))]); continue
        rq = np.full(len(good[0][1]), FLOOR if snap is None else 1.0) if req is None else req  # among stock sizes nothing creeps up on the limit: one that just passes counts
        found = any((r[1] >= 1).all() for r in good)
        u, a = pick(hist, lo, hi, rq, rng, snap, (0.5 if last else None) if found else float(last))
        if u is None: break  # every size there is was tried
        if found and not last and a < np.log(5e-4):  # nothing left to gain where the model is sure: one look at what it is less sure of, then stop
            idle += 1
            if idle > 1: break
            u, _ = pick(hist, lo, hi, rq, rng, snap, -2.0)
            if u is None: break
        if gap(u) < 1e-4:
            if found: break
            u = np.clip(u + 0.05 * rng.standard_normal(k), 0, 1); u = u if snap is None else snap(u[None])[0]
        ev(u)
    return hist
def first(k, runs):  # runs before the model takes over: the part as it is and one per size, two for a single size, at least one run left for the model
    return max(1, min(runs - 1, max(3, k + 1)))

def untried(C, T):  # the points of C once each, without those of T
    C = np.unique(C.round(9), axis=0)
    return C[(np.abs(C[:, None] - np.array(T)).max(2) > 1e-6).all(1)] if len(T) else C
def snapper(lo, hi, G):  # G: per size the values there are, None = any. Moves points in [0, 1] to the nearest one
    def f(C):
        C = np.array(C, float)
        for j, g in enumerate(G):
            if g is not None: v = (np.array(g) - lo[j]) / (hi[j] - lo[j]); C[:, j] = v[np.abs(C[:, j][:, None] - v[None]).argmin(1)] if len(v) < 500 else v[np.clip(np.searchsorted((v[1:] + v[:-1]) / 2, C[:, j]), 0, len(v) - 1)]
        return C
    return f

# --- engine plumbing
def margin(v, kind, req):
    if v is None: return 1e-6
    if req < 0: v, kind, req = -v, "max" if kind == "min" else "min", -req  # a tip that may sink 1.5 mm: "min" -1.5 is "at most 1.5" the other way round
    if req == 0: return 1e6 if (v >= 0 if kind == "min" else v <= 0) else 1e-6
    if kind == "min": return v / req if v > 0 else 1e-6
    return req / v if v > 0 else 1e6

def why(d):  # one-line reason an engine run failed: the last line of the last message in its log.jsonl
    try: m = json.loads([l for l in open(os.path.join(d, "log.jsonl"), encoding="utf-8").read().splitlines() if l.strip()][-1])["msg"]
    except (OSError, ValueError, IndexError, KeyError): return "no log"
    return m.split(" | ")[-1].strip()[:240]

def lost_faces(d):  # whether a run was refused because a face the setup names has no sure match on that shape
    try: return json.loads([l for l in open(os.path.join(d, "log.jsonl"), encoding="utf-8").read().splitlines() if l.strip()][-1])["step"] == "faces"
    except (OSError, ValueError, IndexError, KeyError): return False

def run_engine(d, *mode):
    try: return subprocess.run([sys.executable, "engine.py", d, *mode], cwd=APP, capture_output=True, text=True, timeout=1800, encoding="utf-8", errors="replace").returncode
    except subprocess.TimeoutExpired: return 2

def stage(P, dst, setup, params):  # candidate folder: setup, brief, cad/ sources, inputs/, params.json
    shutil.rmtree(dst, ignore_errors=True); os.makedirs(os.path.join(dst, "cad"))
    shutil.copy(os.path.join(P, setup), os.path.join(dst, "setup.json"))
    if os.path.exists(os.path.join(P, "brief.json")): shutil.copy(os.path.join(P, "brief.json"), dst)
    for f in os.listdir(os.path.join(P, "cad")):
        if f not in SKIP and os.path.isfile(os.path.join(P, "cad", f)): shutil.copy(os.path.join(P, "cad", f), os.path.join(dst, "cad"))
    if os.path.isdir(os.path.join(P, "inputs")): shutil.copytree(os.path.join(P, "inputs"), os.path.join(dst, "inputs"))
    if params is not None: json.dump(params, open(os.path.join(dst, "cad", "params.json"), "w", encoding="utf-8"), indent=2)  # None: part.py's own defaults

def main(P):
    def log(msg):
        contract.log_line(os.path.join(P, "log.jsonl"), "optimize", msg)
        print(f"[optimize] {msg}", flush=True)
    def die(code, msg): log(msg); sys.exit(code)
    J = lambda f: json.load(open(os.path.join(P, f), encoding="utf-8"))
    try: S = J("setup.json")
    except (OSError, ValueError): die(5, "setup.json missing or not valid JSON")
    O = S.get("optimize")
    if not isinstance(O, dict): die(5, "setup.json has no optimize block")
    # --- validate and build the constraint list
    def bad(m): die(5, "invalid optimize block: " + m)
    pr = O.get("params")
    if not isinstance(pr, dict) or not pr: bad("params missing")
    for n, v in pr.items():
        if not (isinstance(v, list) and len(v) == 2 and all(isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) for a in v) and v[0] < v[1]): bad(f"param {n!r} needs [lo, hi], two finite numbers with lo < hi")
    if O.get("objective", "mass") != "mass": bad("objective must be mass")
    names = list(pr); lo, hi = np.array([pr[n] for n in names], float).T
    rd = O.get("round") or {}
    if not isinstance(rd, dict) or set(rd) - set(pr): bad("round needs {param: step or list of sizes}, for params that may change")
    try: G = [dims.sizes(*pr[n], rd[n]) if n in rd else None for n in names]
    except ValueError as ex: bad(f"round: a size {ex}")
    snap = snapper(lo, hi, G) if rd else None
    cons, setups = [], {}  # setups: stem -> setup file name, for limits on other setups
    crit = S.get("criteria") or {}
    if S.get("analysis") == "buckle":
        if crit.get("buckle_required"): cons.append({"name": "bf", "kind": "min", "required": crit["buckle_required"], "source": "criteria.buckle_required", "stem": None})
    elif crit.get("sf_required"): cons.append({"name": "sf", "kind": "min", "required": crit["sf_required"], "source": "criteria.sf_required", "stem": None})
    if S.get("fatigue"): cons.append({"name": "fatigue_n", "kind": "min", "required": S["fatigue"].get("sf_required", 1.0), "source": "fatigue.sf_required", "stem": None})
    lims = O.get("limits", [])
    if not isinstance(lims, list) or not all(isinstance(l, dict) for l in lims): bad("limits must be a list of {probe, min or max}")
    for l in lims:
        f = l.get("setup"); T = S
        if f:
            if not isinstance(f, str) or os.path.basename(f) != f or f in (".", "..") or not f.endswith(".json"): bad(f"setup {f!r} must be the name of a .json file in the part folder")  # no path: a limit reads nothing outside the part
            if not os.path.isfile(os.path.join(P, f)): bad(f"unknown setup file {f!r}")
            try: T = J(f)
            except ValueError: bad(f"{f} is not valid JSON")
        N = T.get("buckle" if T.get("analysis") == "buckle" else "modes", 0) if T.get("analysis") in ("buckle", "modal", "harmonic", "random", "shock") else 0
        ok = set(T.get("probes", {})) | {f"{'bf' if T.get('analysis') == 'buckle' else 'f'}{k}" for k in range(1, N + 1)}
        if l.get("probe") not in ok: bad(f"unknown probe {l.get('probe')!r} in limits" + (f" of {f}" if f else ""))
        stem = os.path.splitext(f)[0] if f else None
        if f: setups[stem] = f
        ks = [k for k in ("min", "max") if k in l]
        if not ks: bad(f"limit on {l.get('probe')} needs min or max")
        if not all(isinstance(l[k], (int, float)) and not isinstance(l[k], bool) and math.isfinite(l[k]) for k in ks): bad(f"limit on {l.get('probe')}: min and max must be finite numbers")
        cons += [{"name": (f"{stem}:{l.get('probe')}" if f else l["probe"]) + (f" ({k})" if len(ks) > 1 else ""), "kind": k, "required": l[k], "source": "limits", "stem": stem, "probe": l["probe"],
                  "any": "step" not in (T.get("probes") or {}).get(l["probe"], {})} for k in ks]  # any: read in every separate load case; with both limits each has its own name, so neither overwrites the other
    if not cons: bad("no constraint (no criteria, fatigue block or limits)")
    whole = lambda x, a, b: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x == int(x) and a <= x <= b
    runs_n, conf_n = O.get("runs", 12), O.get("confirm", 2)
    if not whole(runs_n, 1, RUNS_MAX): bad(f"runs must be a whole number from 1 to {RUNS_MAX}")
    if not whole(conf_n, 0, CONFIRM_MAX): bad(f"confirm must be a whole number from 0 to {CONFIRM_MAX}")
    runs_n, conf_n = int(runs_n), int(conf_n)
    p0 = os.path.join(P, "cad", "params.json"); orig = open(p0, encoding="utf-8").read() if os.path.exists(p0) else None
    cur = json.loads(orig) if orig else {}
    now = {**dims.values(P), **cur}; known = all(n in now for n in names)  # params.json holds only what differs from part.py, so a size nobody changed is read from the list in part.py
    base = [float(now.get(n, (a + b) / 2)) for n, a, b in zip(names, lo, hi)]
    base_params = dict(zip(names, base))

    def values(lv, Lx):  # constraint name -> value from a level.json-like dict (Lx: stem -> the same of an extra setup)
        out = {}
        for c in cons:
            if c["name"] == "sf": out["sf"] = lv.get("sf")
            elif c["name"] == "bf": out["bf"] = min((v for k, v in lv["probes"].items() if k[:2] == "bf" and k[2:].isdigit() and v is not None and v >= 0.01), default=None)  # the lowest that counts, as engine.lowest_buckle: a negative one folds under the load the other way round
            elif c["name"] == "fatigue_n": out["fatigue_n"] = (lv.get("fatigue") or {}).get("n_min")
            else: l_ = Lx[c["stem"]] if c["stem"] else lv; out[c["name"]] = contract.limit_value(l_, c["probe"], c["kind"]) if c["any"] else l_["probes"].get(c["probe"])
        return out
    marg = lambda vals: {c["name"]: margin(vals[c["name"]], c["kind"], c["required"]) for c in cons}
    runs = []
    def coarse(rid, pa):  # coarse engine run of the main setup and every extra setup -> run record
        d = os.path.join(P, "optimize", "size", rid); stage(P, d, "setup.json", {**cur, **(pa or {})} or None); rc = run_engine(d, "coarse"); Lx = {}; bad = d
        for stem, f in setups.items():
            if rc: break
            dx = f"{d}-{stem}"; stage(P, dx, f, {**cur, **(pa or {})} or None); rc = run_engine(dx, "coarse"); bad = dx
            if not rc: Lx[stem] = json.load(open(os.path.join(dx, "fea", "coarse", "level.json"), encoding="utf-8"))
        if rc == 5 and not (lost_faces(bad) and (runs or d0)):  # one shape on which a face cannot be told for sure is left out of the search; the part as it is must have them all
            w = why(bad); hint = f" (the regions in setup.json are fixed coordinates: if one of {', '.join(names)} moves the feature this region sits on, write its coordinates as \"=expr\" in the params, see CONTRACT.md)" if "no nodes" in w or "nearest node" in w else ""
            die(5, f"{rid} {pa}: engine rejected the setup (exit 5): {w}{hint}; see optimize/size/{rid}/log.jsonl")
        r = {"id": rid, "params": pa, "mass_kg": None, "values": {}, "margins": {}, "feasible": False, "rc": rc, "level": "coarse"}
        if rc: r["reason"] = why(bad); return r
        lv = json.load(open(os.path.join(d, "fea", "coarse", "level.json"), encoding="utf-8")); r["mass_kg"] = lv.get("mass_kg")
        if not (isinstance(r["mass_kg"], (int, float)) and math.isfinite(r["mass_kg"]) and r["mass_kg"] > 0):  # no density, or a broken run: nothing to minimise
            r.update(rc=2, mass_kg=None, reason="the run gave no mass (does the material have a density?)"); return r
        for dd in [d] + [f"{d}-{s_}" for s_ in setups]:  # drop the heavy files; level.json, viz and logs stay for inspection
            shutil.rmtree(os.path.join(dd, "mesh"), ignore_errors=True)
            for f_ in (solvers.FRD, solvers.RESULT):
                if os.path.exists(os.path.join(dd, "fea", "coarse", f_)): os.remove(os.path.join(dd, "fea", "coarse", f_))
        r["values"] = values(lv, Lx); r["margins"] = marg(r["values"]); r["feasible"] = all(m >= 1 for m in r["margins"].values())
        return r
    def trying(pa):  # the job's progress: the coarse runs take 0 to COARSE_SHARE of it, one step each; a confirm run (span) the rest
        n = runs_n + (not known); i = len(runs) + (d0 is not None)
        contract.write_progress(P, COARSE_SHARE * min(i / n, 1), f"Trying design {i + 1} of up to {max(n, i + 1)}" + (": " + ", ".join(f"{called.get(k, k)} {v:.4g}" for k, v in pa.items()) if pa else " (as it is now)"), "optimize", i + 1, max(n, i + 1))
    def span(a):  # the engine runs of confirm attempt a (conf_n: putting the part back) report inside this share of the job
        w = (100 - COARSE_SHARE) / (conf_n + 1); lo_ = COARSE_SHARE + w * a
        os.environ["RATCHET_PROGRESS_SPAN"] = f"{P}|{round(lo_)},{round(lo_ + w)},{a + 1},{conf_n + 1}"
    def so_far():  # what was tried stays when the search is stopped
        oskit.save(os.path.join(P, "optimize", "size.json"), json.dumps({"status": "stopped", "objective": "mass", "params": pr, "constraints": [{k: c[k] for k in ("name", "kind", "required", "source")} for c in cons], "runs": runs, "best": None, "confirm_attempts": []}, indent=2))
    def evaluate(x):
        rid = f"r{len(runs) + 1:02d}"; pa = {n: round(float(v), 4) for n, v in zip(names, x)}; trying(pa)
        r = coarse(rid, pa); runs.append(r); rc = r["rc"]; so_far()
        if rc: log(f"{rid} {pa}: engine exit {rc}, infeasible: {r['reason']}"); return None
        log(f"{rid} {pa}: mass {r['mass_kg']:.4g} kg, margins " + " ".join(f"{k} {v:.3f}" for k, v in r["margins"].items()) + (" feasible" if r["feasible"] else " infeasible"))
        return r["mass_kg"], np.array([r["margins"][c["name"]] for c in cons])
    log(f"start: {len(names)} param(s), {len(cons)} constraint(s), {runs_n} coarse runs")
    if runs_n < len(names) + 3: log(f"WARNING: {runs_n} coarse runs is few for {len(names)} param(s): {first(len(names), runs_n)} go to the start, so the search chooses only {runs_n - first(len(names), runs_n)}; use at least {len(names) + 3} runs")
    called = {d["name"]: d["label"] for d in dims.read(P)}  # the words the user knows the dimensions by
    d0 = None
    if not known:  # a size that stands nowhere but in the code of part.py: the current design is what part.py builds by itself, not the midpoint the search starts from
        trying(None); d0 = coarse("r00-defaults", None)
        log("baseline: part.py defaults (not in cad/params.json)" + (f": mass {d0['mass_kg']:.4g} kg" if not d0["rc"] else f": engine exit {d0['rc']}, baseline unknown"))
    hist = search(evaluate, [pr[n] for n in names], base, runs_n, snap=snap)
    if not any(r["rc"] == 0 for r in runs): die(2, "no coarse run completed; see optimize/size/r01/log.jsonl")
    b0 = (d0 if not d0["rc"] else None) if d0 else runs[0] if runs[0]["rc"] == 0 else None
    fv = lambda v: "n/a" if v is None else f"{v:.4g}"
    def fails(r):  # the constraints a run misses, e.g. "fatigue_n 0.96 < 1.0"
        return ", ".join(f"{c['name']} {fv(r['values'].get(c['name']))} {'<' if c['kind'] == 'min' else '>'} {c['required']}" for c in cons if r["margins"].get(c["name"], 1) < 1)
    b_inf = f"baseline infeasible: {fails(b0)}" if b0 and not b0["feasible"] else None
    if b_inf: log(b_inf + " (coarse): any mass change below is the cost of becoming feasible, not a regression")
    out = {"status": "no feasible run", "objective": "mass", "params": pr, "constraints": [{k: c[k] for k in ("name", "kind", "required", "source")} for c in cons],
           "baseline": {"params": base_params if known else None, "source": "cad/params.json" if known else "part.py defaults",
                        "mass_kg": b0 and b0["mass_kg"], "margins": b0 and b0["margins"], "values": b0 and b0["values"],
                        "feasible": b0 and b0["feasible"], "infeasible_reason": b_inf}, "runs": runs, "best": None, "confirm_attempts": []}
    rng = np.random.default_rng(1); req = np.full(len(cons), FLOOR)
    best = min((r for r in runs if r["feasible"]), key=lambda r: r["mass_kg"], default=None)
    ok_ = [r for r in runs if r["rc"] == 0]
    same = lambda a: np.allclose(np.array(a, float), float(a[0]), rtol=1e-6, atol=0, equal_nan=True)
    if len({tuple(r["params"].values()) for r in ok_}) > 1 and same([r["mass_kg"] or np.nan for r in ok_]) and all(same([np.nan if r["values"].get(c["name"]) is None else r["values"][c["name"]] for r in ok_]) for c in cons):
        log(f"no sensitivity: {len(ok_)} runs with different {', '.join(names)} gave the same mass and constraint values; cad/part.py does not read these params from cad/params.json")
        out["status"] = "no sensitivity"; best = None
    def restore():  # cad/params.json as it was before the confirm runs
        if orig is None:
            if os.path.exists(p0): os.remove(p0)
        else: oskit.save(p0, orig.encode("utf-8"))
    try:
        for a in range(conf_n if best else 0):
            # --- confirm: full engine on the part folder with the candidate's params, and on each extra setup
            pa = best["params"]; oskit.save(p0, json.dumps({**cur, **pa}, indent=2)); log(f"confirm {a + 1}: {best['id']} {pa}")
            span(a); rcs = [run_engine(P)]; Lx = {}
            for stem, f in setups.items():
                dx = os.path.join(P, "optimize", "size", f"confirm-{stem}"); stage(P, dx, f, {**cur, **pa}); rcs.append(run_engine(dx))
                if rcs[-1] in (0, 1): Lx[stem] = json.load(open(os.path.join(dx, "results.json"), encoding="utf-8"))["levels"]["fine"]
            os.environ.pop("RATCHET_PROGRESS_SPAN")
            rc = next((c for c in rcs if c not in (0, 1)), 0)  # a signal kill (-9 OOM) is a failure too
            if rc == 5: die(5, "engine rejected the setup in the confirm run (exit 5)")
            at = {"attempt": a + 1, "run": best["id"], "params": pa, "rc": rc, "pass": False}
            if rc in (0, 1):
                R = J("results.json"); fvd = {**R["levels"]["fine"], "sf": (R.get("sf") or {}).get("value"), "fatigue": R.get("fatigue")}
                at["values"] = values(fvd, Lx); at["margins"] = marg(at["values"]); at["pass"] = all(m >= 1 for m in at["margins"].values())
                at["converged"] = R["converged"]; at["mass_kg"] = J(os.path.join("cad", "props.json"))["mass_kg"]
                log(f"confirm {a + 1} fine margins " + " ".join(f"{k} {v:.3f}" for k, v in at["margins"].items()) + (" PASS" if at["pass"] else " FAIL"))
            else: log(f"confirm {a + 1}: engine exit {rc}")
            out["confirm_attempts"].append(at)
            if at["pass"]:
                bm = b0 and b0["mass_kg"]
                out["best"] = {"params": pa, "mass_kg": at["mass_kg"], "mass_change_pct": bm and 100 * (at["mass_kg"] / bm - 1), "baseline_feasible": b0 and b0["feasible"], "values": at["values"], "margins": at["margins"], "converged": at["converged"], "level": "fine"}
                out["status"] = "confirmed"
                for stem in setups:  # stage the confirmed extra analyses in analyses/<name>/, so the console and the zip show them
                    dst = os.path.join(P, "analyses", stem[6:] if stem.startswith("setup-") else stem); shutil.rmtree(dst, ignore_errors=True)
                    shutil.copytree(os.path.join(P, "optimize", "size", f"confirm-{stem}"), dst)
                break
            out["status"] = "confirm failed"
            if a + 1 < conf_n and "margins" in at:  # calibrate: raise the surrogate requirement by the coarse/fine margin ratio, re-pick
                for i, c in enumerate(cons):
                    mf, mc = at["margins"][c["name"]], best["margins"][c["name"]]
                    if math.isfinite(mf) and math.isfinite(mc) and 0 < mf < mc: req[i] = max(req[i], 1.01 * best["margins"][c["name"]] / at["margins"][c["name"]])  # coarse margin that gives fine 1.01
                u = repick(hist, lo, hi, req, rng, snap)
                if u is None: break
                res = evaluate(lo + u * (hi - lo)); hist.append((lo + u * (hi - lo), res))
                best = runs[-1] if runs[-1]["feasible"] else None
                if not best: break
            else: break
    except BaseException:  # an engine that rejects the setup (exit 5), a crash or a stop: the rejected candidate does not stay in cad/params.json
        if out["status"] != "confirmed": restore()
        raise
    if out["status"] == "confirm failed":  # put the part back as it was and make results.json match it
        restore()
        span(conf_n); rc = run_engine(P)
        if rc not in (0, 1): out["results_stale"] = True; log(f"no confirmed design: original params restored, but the restore engine run failed (exit {rc}): results.json is stale (from a candidate run), re-run engine.py")
        else: log("no confirmed design: original params restored")
    json.dump(out, open(os.path.join(P, "optimize", "size.json"), "w", encoding="utf-8"), indent=2)
    # --- report block
    bs, f = out["best"], fv
    t = ["## Size optimization (size.py)", "", f"Status: **{out['status']}**. Minimise mass over " + ", ".join(f"{n} in [{a}, {b}]" for n, (a, b) in pr.items()) + f". {len(runs)} coarse runs, {len(out['confirm_attempts'])} confirm attempt(s)." + (f" Fine run {'converged' if bs['converged'] else '**Unconverged**'}." if bs else ""), ""]
    if bs and b0:
        t += [f"**{b_inf}** (coarse run): the mass change below is the cost of becoming feasible, not a regression." if b_inf else "", "", "| | Baseline (coarse" + (", infeasible" if b_inf else "") + ") | Best (fine) | Required |", "|---|---|---|---|"] + [f"| {n} (param) | {f'{base_params[n]:.4g}' if known else 'part.py default'} | {bs['params'][n]:.4g} | |" for n in names]
        t += [f"| mass (kg) | {f(b0['mass_kg'])} | {f(bs['mass_kg'])} ({bs['mass_change_pct']:+.1f}%) | |"]
        t += [f"| {c['name']} | {f(b0['values'].get(c['name']))} | {f(bs['values'].get(c['name']))} | {'>=' if c['kind'] == 'min' else '<='} {c['required']} |" for c in cons] + [""]
    for at in out["confirm_attempts"]:  # what the fine confirm runs found (the coarse table's "Feasible" is the coarse verdict only)
        t += [f"Confirm {at['attempt']} (run {at['run']}, " + ", ".join(f"{k} {v:.4g}" for k, v in at["params"].items()) + "): " + (f"engine exit {at['rc']}" if at["rc"] not in (0, 1) else "fine " + ", ".join(f"{k} {f(at['values'].get(k))} (margin {m:.3f})" for k, m in at["margins"].items()) + (" PASS" if at["pass"] else " FAIL: " + ", ".join(k for k, m in at["margins"].items() if m < 1) + " below required")) + "."]
    if out["status"] == "confirm failed": t += ["", "No candidate passed the fine confirm run, so the original params were restored."]
    t += [""]
    if out.get("results_stale"): t += ["**Stale results:** the engine run that restores the original params failed, so results.json does not match cad/params.json. Re-run engine.py.", ""]
    t += ["| Run | " + " | ".join(names) + " | mass (kg) | " + " | ".join(c["name"] for c in cons) + " | Feasible (coarse) |", "|---" * (len(names) + len(cons) + 3) + "|"]
    t += [f"| {r['id']} | " + " | ".join(f"{r['params'][n]:.4g}" for n in names) + f" | {f(r['mass_kg'])} | " + " | ".join(f(r["values"].get(c["name"])) for c in cons) + f" | {'yes' if r['feasible'] else 'no' if not r['rc'] else 'failed'} |" for r in runs]
    splice_report(os.path.join(P, "report.md"), "size", "\n".join(t))
    log(f"{out['status']}" + (f": {bs['params']} mass {bs['mass_kg']:.4g} kg ({bs['mass_change_pct']:+.1f}% vs {'infeasible ' if b_inf else ''}baseline)" if bs and bs["mass_change_pct"] is not None else ""))
    sys.exit(0 if out["status"] == "confirmed" else 1)  # "no sensitivity" exits 1: nothing was optimized

if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 stdout whatever the Windows code page
    try: main(os.path.abspath(sys.argv[1]))
    except SystemExit: raise
    except Exception:
        import traceback; print("[optimize] unexpected failure: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:])); sys.exit(2)
