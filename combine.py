"""Combinations of load cases: 1.35 x dead + 1.5 x wind, added up from the solved cases, and the worst case at every point (CONTRACT.md
"Combinations of load cases"). Stresses, displacements and support forces of a linear part add up, von Mises stress and safety factor do not:
those are worked out from the summed stresses. A combination then goes through everything a load case goes through: probes, verdict, layer
strength, pictures and the 3D view."""
import numpy as np
from connections import step_names


def of(su): return su.get("combinations") or []
def names(su): return step_names(su) + [c["name"] for c in of(su)]  # every case a result has: the solved ones, then the combinations
def both_sides(su): return bool(su.get("shell") and of(su))  # a sheet needs the stress of both sides: `stress` in job.res is that of the side with the larger one, and that side can change in a sum


def _sum(su, vals, c):  # the combination c of one value per solved case
    sn = step_names(su); return sum(f * vals[sn.index(k)] for k, f in c["factors"].items())


def _rows_like(first, x):  # the value rows of block x in the node order of block `first`; the solver need not write the cases in one order
    if len(x) == len(first) and np.array_equal(x[:, 0], first[:, 0]): return x[:, 1:]
    o = np.argsort(x[:, 0], kind="stable"); k = np.minimum(np.searchsorted(x[o, 0], first[:, 0]), max(len(x) - 1, 0))
    if len(x) != len(first) or (x[o[k], 0] != first[:, 0]).any(): raise ValueError("the load cases have results on different nodes: they cannot be added up")
    return x[o[k], 1:]


def blocks(su, B):  # {"STRESS": [...], "DISP": [...]} as read from the solver, rows [node, values...]: with one more array per combination
    n = len(step_names(su))
    for k, b in B.items():
        if of(su) and len(b) == n: B[k] = b + [np.column_stack([b[0][:, 0], _sum(su, [_rows_like(b[0], x) for x in b], c)]) for c in of(su)]
    return B


def forces(su, re, cres):  # adds the combinations to the support forces {case: rows of Supports.reactions} and to the forces in pins and couplings {connection: {case: {...}}}
    sn = step_names(su)
    for c in of(su):
        use = [(re[s], f) for s, f in c["factors"].items() if s in re]
        if len(use) == len(c["factors"]):
            by = [({row[0]: row for row in r}, f) for r, f in use]  # by support name: the rows of two cases need not stand in one order
            if all(len(m) == len(r) and set(m) == set(by[0][0]) for (m, _), (r, _) in zip(by, use)): re[c["name"]] = [(nm, sum(f * m[nm][1] for m, f in by), sum(f * m[nm][2] for m, f in by), at) for nm, _, _, at in use[0][0]]
        for ss in cres.values():
            on = [s for s in c["factors"] if s in ss]  # a remote load has no row for a case without it: no force from there, and its motion there is not known
            ks = [k for k in ("force", "moment", *(("u", "rot") if len(on) == len(c["factors"]) else ())) if on and all(k in ss[s] for s in on)]
            if ks: ss[c["name"]] = {k: [float(x) for x in sum(c["factors"][s] * np.array(ss[s][k], float) for s in on)] for k in ks}


def text(c): return " ".join(f"{'-' if f < 0 else '+' if i else ''} {abs(f):g} x {s}".strip() for i, (s, f) in enumerate(c["factors"].items()))


def text_lines(su, fi):  # the same for the MCP reply
    st = fi.get("stress_steps") or {}
    return [f"combination {c['name']} = {text(c)}" + (f": criteria stress {st[c['name']]:.5g} MPa" if c["name"] in st else "") for c in of(su)]
