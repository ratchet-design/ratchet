"""Stress-history fatigue on the static load steps of a solved level.
Per node, for every pair of steps of one cycle: sa = half the von Mises of the difference of the two states; sm = von Mises of the
midpoint of that pair where its largest-magnitude principal stress is tensile (a tie, pure shear, counts as tension); where the
compressive one is larger it falls off linearly to 0 at pure compression: sm = von Mises * clip(1 + (s1 + s3) / (s1 - s3), 0, 1),
so sm never jumps as the midpoint passes pure shear, and it is never below the plain "0 when compressive" rule; n = 1/(sa/Sf + sm/Sut) (Goodman).
The pair with the lowest n counts. That need not be the one with the largest swing: a smaller swing about a high tension can be worse.
Usage: python fatigue.py <part_dir> [tag]   (also called by engine.py). Writes fea/<tag>/fatigue.json = {node id: n}; returns the results.json block."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solvers
from viz import _P10, fixed_text, mises, principal_stresses, read_inp
from connections import step_names

CAP = 100.0  # n above this is stored as 100 (a node with no stress has n = inf)


def criterion(t, sf, sut):
    """t[step, node, 6] over one cycle -> (n, sa, sm) per node."""
    if len(t) < 2: raise ValueError("a cycle needs at least 2 load steps")
    sa, sm, worst = (np.zeros(t.shape[1]) for _ in range(3))
    for i in range(len(t) - 1):
        for j in range(i + 1, len(t)):
            a, mid = mises(t[i] - t[j]) / 2, (t[i] + t[j]) / 2; m = mises(mid)
            k = np.flatnonzero(a / sf + m / sut > worst)  # only there can this pair be the worst so far
            if not len(k): continue
            p = principal_stresses(mid[k]); span = p[:, 2] - p[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"): r = np.where(span > 1e-12 * np.maximum(np.abs(p).max(1), 1.0), (p[:, 2] + p[:, 0]) / span, 1.0)
            mk = m[k] * np.clip(1.0 + r, 0.0, 1.0)  # 1 where tension leads (r >= 0, the tie included), down to 0 at pure compression (r = -1): continuous
            use = a[k] / sf + mk / sut; up = use > worst[k]; k = k[up]
            worst[k], sa[k], sm[k] = use[up], a[k], mk[up]
    with np.errstate(divide="ignore"): return 1 / worst, sa, sm


def in_blocks(rows, judge, size=16384):
    """judge(t[step, node, 6]) -> arrays per node, for all nodes a block at a time: what it works on stays in the cache and small."""
    parts = [judge(np.stack([r[a:a + size, :6] for r in rows])) for a in range(0, len(rows[0]), size)]
    return [np.concatenate(p) for p in zip(*parts)]


def write_factors(path, ids, v):
    """{node id: factor} as JSON with four digits or more, formatted as arrays."""
    low = float(v.min(initial=CAP)); ids = np.asarray(ids, np.int64)
    if not low > 1e-6 or not np.isfinite(v).all(): text = json.dumps({str(i): float(f"{x:.4g}") for i, x in zip(ids.tolist(), v.tolist())}, separators=(",", ":")).encode()
    else:
        k = fixed_text(ids[:, None])[:, 0]; k[:, -2:] = 34, 58  # the closing quote and the colon; the other quote stands before the first digit
        k[np.arange(len(k)), k.shape[1] - 3 - np.maximum(np.searchsorted(_P10, ids, "right"), 1)] = 34
        text = b"{" + np.hstack([k, fixed_text(v[:, None], 3 - min(int(np.floor(np.log10(low))), 0))[:, 0]]).tobytes()[:-2] + b"}"
    with open(path, "wb") as f: f.write(text)


def load_stress_steps(pd, tag, names, use=None, preloaded=None, setup=None):
    """The nodal stress tensors of a solved level, one array [node, 6] per step with the nodes in the same order, and the mask of the excluded nodes."""
    if preloaded is not None:
        ids, xyz, S, out = preloaded["ids"], preloaded["xyz"], preloaded["S"], preloaded["excluded"]
        want = len(names) if use is not None else max(len(names), 1)
        if use is not None: S = S[:want]  # a cycle runs through the solved steps; the combinations stand behind them
        if len(S) != want: raise ValueError(f"the result has {len(S)} STRESS blocks for {len(names)} steps")
        if out.all(): raise ValueError("every node is excluded")
        rows = [S[names.index(nm)] for nm in use] if use is not None else S
        return ids, xyz, rows, out
    ids, xyz, *_ = read_inp(f"{pd}/mesh/part-{tag}.inp")
    S = solvers.result_blocks(f"{pd}/fea/{tag}", setup=setup)["STRESS"]
    want = len(names) if use is not None else max(len(names), 1)
    if len(S) != want: raise ValueError(f"the result has {len(S)} STRESS blocks for {len(names)} steps")
    keep = np.isin(ids, S[0][:, 0].astype(np.int64)); ids, xyz = ids[keep], xyz[keep]  # rigid-body ref nodes have no stress
    blocks = [S[names.index(nm)] for nm in use] if use is not None else S
    rows = []
    for b in blocks:
        o = np.argsort(b[:, 0], kind="stable"); bi = b[o, 0].astype(np.int64); k = np.minimum(np.searchsorted(bi, ids), len(bi) - 1)
        if (bi[k] != ids).any(): raise KeyError(int(ids[bi[k] != ids][0]))
        rows.append(b[o[k], 1:7])
    ex = f"{pd}/fea/{tag}/excluded.json"
    out = np.isin(ids, json.load(open(ex, encoding="utf-8"))) if os.path.exists(ex) else np.zeros(len(ids), bool)
    if out.all(): raise ValueError("every node is excluded")
    return ids, xyz, rows, out


def spots(n, xyz, keep, count, apart):
    """Lowest-n nodes at least `apart` mm from each other, so each row is a different hot spot."""
    picked, left = [], np.flatnonzero(keep)
    while len(left) and len(picked) < count:
        i = left[n[left].argmin()]; picked.append(i)
        left = left[np.linalg.norm(xyz[left] - xyz[i], axis=1) >= apart]
        if not apart > 0: left = left[left != i]
    return picked


def run(pd, tag, setup, size, preloaded=None, raw_out=None):
    fc = setup["fatigue"]; sf, sut = float(fc["Sf_MPa"]), float(fc["Sut_MPa"])
    names = step_names(setup)  # a bolt adds the first step `preload`
    use = fc.get("steps") or [n for n in names if n != "preload"]
    if not names or not set(use) <= set(names) or len(set(use)) < 2: raise ValueError(f"fatigue needs >= 2 different static steps from {names}, got {use}")
    ids, xyz, t, out = load_stress_steps(pd, tag, names, use, preloaded=preloaded, setup=setup)
    n, sa, sm = in_blocks(t, lambda b: criterion(b, sf, sut))
    n_cap = np.minimum(n, CAP)
    if raw_out is not None: raw_out["fatigue"] = (ids, n_cap)
    write_factors(f"{pd}/fea/{tag}/fatigue.json", ids, n_cap)
    sp = spots(n, xyz, ~out, 5, 2 * size)
    row = lambda i: {"node": int(ids[i]), "xyz": [round(float(x), 3) for x in xyz[i]], "n": round(float(n_cap[i]), 4), "sa_MPa": round(float(sa[i]), 2), "sm_MPa": round(float(sm[i]), 2)}  # n capped: a node with no stress has n = inf, which JSON cannot hold
    w = row(sp[0]); req = fc.get("sf_required", 1.0)
    return {"n_min": w["n"], "node": w["node"], "xyz": w["xyz"], "sa_MPa": w["sa_MPa"], "sm_MPa": w["sm_MPa"], "Sf_MPa": sf, "Sut_MPa": sut,
            "steps": use, "required": req, "pass": w["n"] >= req, "spots": [row(i) for i in sp]}


if __name__ == "__main__":
    pd, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "fine")
    su = json.load(open(f"{pd}/setup.json", encoding="utf-8")); m = su["mesh"]
    r = run(pd, tag, su, m["size_mm"] / m.get("refine", 1.5) if tag == "fine" else m["size_mm"])
    print(json.dumps({k: r[k] for k in ("n_min", "node", "xyz", "sa_MPa", "sm_MPa", "required", "pass")}))
