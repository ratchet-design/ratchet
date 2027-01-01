"""Is this solid a thin sheet, and how thick is it? Read from the drawing of the shape (viz/cad.json: triangles with the CAD face they lie on), without a CAD kernel.
The thickness is the distance between the two skins, measured straight through the material from many points of every face. It is offered for the setup block "shell"
(CONTRACT.md "Shell elements"), which meshes the faces of one skin only. A part that is not one sheet of one thickness is refused, in words a person can use.
Lengths mm."""
import json, sys
import numpy as np

POINTS, SAME = 1500, 0.05   # points measured from; how far a distance may be off the thickness and still be it
THIN, FAIR = 3, 8           # a sheet less than 3 thicknesses wide is a block; under 8 a solid mesh is the better model
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)
mm = lambda x: f"{x:.3g} mm"


def first_hits(O, D, P, U, W):  # the first triangle each ray meets: (distance or inf, triangle)
    t, hit = np.full(len(O), np.inf), np.zeros(len(O), int); step = max(1, int(4e6 // max(len(P), 1)))
    for a in range(0, len(O), step):
        o, d = O[a:a + step, None], D[a:a + step, None]; h = np.cross(d, W[None]); det = (U[None] * h).sum(2)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = 1 / det; s = o - P[None]; u = f * (s * h).sum(2); q = np.cross(s, U[None]); v = f * (d * q).sum(2); r = f * (W[None] * q).sum(2)
            r[~((np.abs(det) > 1e-14) & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (r > 1e-7))] = np.inf
        k = r.argmin(1); t[a:a + step], hit[a:a + step] = r[np.arange(len(k)), k], k
    return t, hit


def measure(vz):
    """{"thickness_mm", "sides": [{"faces", "name"}, ...], "note"} or {"why": the sentence}. vz: the dict of viz/cad.json. The outside comes first, on a flat sheet the side that looks along +X, +Y or +Z."""
    X, T, F = np.array(vz["vertices"], float).reshape(-1, 3), np.array(vz["triangles"], int).reshape(-1, 3), np.array(vz.get("face_ids") or [], int)
    if not len(T) or len(F) != len(T): return {"why": "This part has no faces yet, so its thickness cannot be measured."}
    P, U, W = X[T[:, 0]], X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]; N = np.cross(U, W); A = np.linalg.norm(N, axis=1) / 2; ok = A > 1e-12 * A.max(); T, F, P, U, W, N, A = (a[ok] for a in (T, F, P, U, W, N, A)); N = unit(N)
    vol = float((P * np.cross(P + U, P + W)).sum()) / 6; diag = float(np.linalg.norm(np.ptp(X, axis=0)))
    if vol < 0: N, vol = -N, -vol
    ids = np.unique(F); area = {int(f): float(A[F == f].sum()) for f in ids}; total = sum(area.values())
    rng = np.random.default_rng(0); pick = np.concatenate([rng.choice(np.flatnonzero(F == f), n := int(np.clip(round(POINTS * area[f] / total), 12, 400)), p=A[F == f] / area[f]) for f in map(int, ids)])
    r1, r2 = np.sqrt(rng.random(len(pick))), rng.random(len(pick)); O = P[pick] + (r1 * (1 - r2))[:, None] * U[pick] + (r1 * r2)[:, None] * W[pick]; w = np.array([area[f] for f in F[pick]]) / np.bincount(F[pick])[F[pick]]
    t, hit = first_hits(O - 1e-6 * diag * N[pick], -N[pick], P, U, W); face = np.isfinite(t) & ((N[pick] * N[hit]).sum(1) < -0.99)   # what looks back at it from the other side
    if not face.any(): return {"surface": True} if abs(vol) < 1e-6 * total * diag else {"why": "This part has no two sides that run parallel, so it is not a sheet of one thickness."}
    o = np.argsort(t[face]); cw = np.cumsum(w[face][o]); t0 = float(t[face][o][np.searchsorted(cw, cw[-1] / 2)]); t0 = float(np.median(t[face & (np.abs(t - t0) <= SAME * t0)]))
    near = face & (np.abs(t - t0) <= SAME * t0); share = {f: near[F[pick] == f].mean() for f in area}; skin = {f for f in area if share[f] > 0.5}
    # faces that share an edge: two points of the drawing on both
    _, at = np.unique(np.round(X / (1e-6 * diag)).astype(np.int64), axis=0, return_inverse=True); at = at.ravel(); pts = {f: set(at[T[F == f]].ravel().tolist()) for f in area}
    left, sides = set(skin), []
    while left:
        part, new = set(), {max(left, key=area.get)}
        while new: left -= new; part |= new; new = {g for g in left if any(len(pts[g] & pts[f]) > 1 for f in new)}
        sides.append(part)
    S = [sum(area[f] for f in p) for p in sides]; other = [f for f in area if f not in skin]
    if len(sides) == 2:
        odd = [f for f in other if not all(any(len(pts[f] & pts[g]) > 1 for g in p) for p in sides)]   # neither side of the sheet nor a cut edge from one to the other
        cross = [bool(near[(m := np.isin(F[pick], list(a)))].any()) and np.isin(F[hit[near & m]], list(b)).mean() > 0.95 for a, b in (sides, sides[::-1])]
        if sum(area[f] for f in odd) > 0.02 * sum(S): f = max(odd, key=area.get); d = t[(F[pick] == f) & face]; return {"why": f"The part is {mm(t0)} thick for the most part, but at face {f} it is " + (f"{mm(float(np.median(d)))}. " if len(d) and abs(np.median(d) - t0) > SAME * t0 else "not. ") + "A thin sheet has one thickness everywhere.", "face": f}
        if all(cross) and abs(vol - t0 * sum(S) / 2) <= 0.05 * vol and abs(S[0] - S[1]) < 0.7 * max(S):
            rim = sum(area[f] for f in other); wide = 2 * (sum(S) / 2) / (rim / t0) / t0 if rim > 1e-9 * total else np.inf   # how many thicknesses it is wide: twice its surface over the length of its edge
            if wide < THIN: return {"why": f"The part is {mm(t0)} thick and only about {mm(wide * t0)} wide. That is a block, not a thin sheet."}
            two = [{"faces": sorted(p), "name": n} for p, n in zip(sides, names(sides, S, F, N, A, area))]; t0 = round(t0, 2) if abs(round(t0, 2) - t0) < 2e-3 * t0 else float(f"{t0:.4g}")
            return {"thickness_mm": t0, "sides": two[::-1] if two[1]["name"] == "Outside" or "+" in two[1]["name"] else two, **({"note": f"It is only about {wide:.0f} times as wide as it is thick. Calculated as a solid it is closer to the truth."} if wide < FAIR else {})}
    lens = [float(np.median(t[(F[pick] == f) & face])) for f in area if ((F[pick] == f) & face).any() and area[f] > 0.02 * total]; lens = [x for x in lens if x > 0]
    return {"why": "This part is not one sheet of one thickness" + (f": between its larger faces the material is from {mm(min(lens))} to {mm(max(lens))} thick." if lens and max(lens) > (1 + SAME) * min(lens) else ".")}


def names(sides, S, F, N, A, area):  # a flat sheet and one bent both ways: where its largest face looks; one bent to one side: outside and inside
    big = [max(p, key=area.get) for p in sides]; flat = all(np.linalg.norm((N[m] * A[m, None]).sum(0)) > 0.9999 * A[m].sum() for m in (np.isin(F, list(p)) for p in sides))
    if not flat and abs(S[0] - S[1]) > 1e-3 * max(S): return ["Outside", "Inside"] if S[0] > S[1] else ["Inside", "Outside"]
    out = []
    for f in big: d = unit((N[F == f] * A[F == f, None]).sum(0)); i = int(np.abs(d).argmax()); out.append(f"The {'−' if d[i] < 0 else '+'}{'XYZ'[i]} side")
    return out if out[0] != out[1] else ["One side", "The other side"]


if __name__ == "__main__": print(json.dumps(measure(json.load(open(sys.argv[1], encoding="utf-8"))), indent=1, ensure_ascii=False))
