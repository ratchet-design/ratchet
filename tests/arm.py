"""A small excavator arm of five bodies (boom, stick, bucket and two rigid struts in the place of the cylinders), joined with pins, and its forces by hand.
  python tests/arm.py hand          the pin forces from equilibrium alone (no solver, no mesh)
  python tests/arm.py step FILE     writes the arm as one STEP with five named solids (build123d)
  python tests/arm.py run OUT       the whole way of a user through the MCP tools: import, solids, proposed joints, setup, solve; what they said and the forces go to the folder OUT
The arm lies in the xy plane and is symmetric about z = 0. Every joint is a clevis: two pins, one at each side (z > 0 and z < 0), which share the force. Units mm, N."""
import json, math, os, sys

A, B = (0, 0), (200, 40)                                  # the boom on the machine: a fixed pin, and a support that holds y alone
C, D, E = (600, 150), (380, 220), (550, 290)              # boom-stick pin; the strut from the boom (D) to the stick (E)
G, F, H, T = (720, -200), (740, 60), (800, -170), (640, -360)  # stick-bucket pin; the strut from the stick (F) to the bucket (H); the tooth
P = (4000.0, 1500.0)                                      # the ground on the tooth
JOINTS = {"C": ("BOOM", "STICK"), "D": ("BOOM", "STRUT1"), "E": ("STICK", "STRUT1"), "F": ("STICK", "STRUT2"), "G": ("STICK", "BUCKET"), "H": ("BUCKET", "STRUT2")}


def statics():
    """{joint: force (x, y) on the FIRST body of JOINTS[joint] from the pin}, A and B: force of the support on the boom."""
    x = lambda a, b: a[0] * b[1] - a[1] * b[0]; d = lambda a, b: (b[0] - a[0], b[1] - a[1]); mul = lambda k, v: (k * v[0], k * v[1]); add = lambda *v: (sum(a[0] for a in v), sum(a[1] for a in v))
    u = lambda a, b: mul(1 / math.dist(a, b), d(a, b)); u1, u2 = u(D, E), u(F, H)
    N2 = -x(d(G, T), P) / x(d(G, H), u2)  # moments on the bucket about G; N > 0: the strut pushes its ends apart
    N1 = -x(d(C, T), P) / x(d(C, E), u1)  # moments on stick + strut 2 + bucket about C
    By = -x(d(A, T), P) / (B[0] - A[0])   # moments on the whole arm about A
    s1, s2 = mul(N1, u1), mul(N2, u2)     # the pushes on E and on H
    return {"A": (-P[0], -P[1] - By), "B": (0.0, By), "C": add(P, s1), "D": mul(-1, s1), "E": s1, "F": mul(-1, s2), "G": add(P, s2), "H": s2}, N1, N2


def hand():
    R, N1, N2 = statics(); size = lambda v: math.hypot(*v)
    how = {"A": "whole arm: -P - B", "B": "whole arm, moments about A: By = -(T x P) / Bx", "C": "stick + strut 2 + bucket: on the stick -P - N1 u1, on the boom the opposite", "D": "-N1 u1", "E": "N1 = -((T-C) x P) / ((E-C) x u1), force N1 u1, u1 = (E-D)/|E-D|",
           "F": "-N2 u2", "G": "bucket: on the bucket -P - N2 u2, on the stick the opposite", "H": "N2 = -((T-G) x P) / ((H-G) x u2), force N2 u2, u2 = (H-F)/|H-F|"}
    print(f"P = {P} N on the tooth {T}; strut 1 pushes with {N1:.1f} N, strut 2 with {N2:.1f} N\n| Pin | Force on | Fx (N) | Fy (N) | Size (N) | From |\n|---|---|---|---|---|---|")
    for k in "ABCDEFGH": print(f"| {k} | {JOINTS[k][0] if k in JOINTS else 'BOOM'} | {R[k][0]:.1f} | {R[k][1]:.1f} | {size(R[k]):.1f} | {how[k]} |")


def step(path):
    from build123d import Align, Box, Circle, Compound, Cylinder, Polygon, Pos, Rot, SlotCenterToCenter, export_step, extrude
    slot = lambda a, b, r: Pos((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) * Rot(0, 0, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))) * SlotCenterToCenter(math.dist(a, b), 2 * r)
    plate = lambda sk, z0, z1: Pos(0, 0, z0) * extrude(sk, z1 - z0)
    rod = lambda p, r, z0, z1: Pos(p[0], p[1], (z0 + z1) / 2) * Cylinder(r, z1 - z0)
    def pins(s, p, z0, shoulder, end, r=10):  # one pin with a shoulder at each side
        for k in (1, -1): s += rod(p, r + 5, *sorted((k * z0, k * shoulder))) + rod(p, r, *sorted((k * shoulder, k * end)))
        return s
    def pair(sk, z0, z1, bar, r):  # two side plates and the bar between them
        return plate(sk, z0, z1) + plate(sk, -z1, -z0) + rod(bar, r, -z0 - 1, z0 + 1)
    hole = lambda s, *ps: s - [rod(p, 10, -60, 60) for p in ps]
    boom = hole(plate(slot(A, B, 35) + slot(B, D, 35) + slot(D, C, 35), -12, 12), A, B); boom = pins(pins(boom, C, 12, 13.5, 25), D, 12, 25, 37)
    mid = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    stick = hole(pair(slot(E, C, 30) + slot(C, G, 30) + slot(C, F, 30), 14, 24, mid(C, G), 15), C, G); stick = pins(pins(stick, E, 24, 25, 37), F, 24, 25, 37)
    bucket = plate(slot(G, H, 30) + Polygon((620, -360), (660, -360), (800, -170), (700, -200), align=None), -12, 12); bucket = pins(pins(bucket, G, 12, 13.5, 25), H, 12, 25, 37)
    strut = lambda a, b: hole(pair(slot(a, b, 25), 26, 36, mid(a, b), 10), a, b)
    out = []
    for n, s in (("Boom", boom), ("Stick", stick), ("Bucket", bucket), ("Strut1", strut(D, E)), ("Strut2", strut(F, H))):
        assert len(s.solids()) == 1, (n, len(s.solids())); s = s.solid(); s.label = n; out.append(s); print(f"{n}: {s.volume:.0f} mm3")
    export_step(Compound(label="Arm", children=out), path)


def run(out):
    """import_step, inspect_part, submit_job, job_status and job_results, as an assistant calls them for a user."""
    import re, time
    from pathlib import Path
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True); f = out / "arm.step"; step(str(f))
    import test_mcp as t  # its server, its client and a parts folder of its own
    srv = t.server._get_wrapped_function()(); next(srv)
    say = lambda n, s: ((out / f"{n}.txt").write_text(s, encoding="utf-8"), print(f"--- {n}\n{s[:6000]}", flush=True))
    try:
        _, s, _ = t.call("import_step", path=str(f), name="Arm"); say("1-import", s); pid = re.search(r"part_id: (\S+)", s).group(1); pd = t.PARTS / pid
        _, s, _ = t.call("inspect_part", part_id=pid); say("2-inspect", s)
        import assembly
        steel = {"name": "S355", "E_MPa": 210000, "nu": 0.3, "yield_MPa": 355, "density_t_mm3": 7.85e-9}
        faces = {q["id"]: q for q in json.loads((pd / "cad" / "faces.json").read_text(encoding="utf-8"))}; pr = assembly.propose(assembly.load(str(pd)), {}); say("3-proposal", json.dumps(pr, indent=1))
        at = lambda p: [i for i, q in faces.items() if q["type"] == "Cylinder" and math.dist(q["centroid"][:2], p) < 1 and abs(q["centroid"][2]) < 1]
        tooth = [i for i, q in faces.items() if q["type"] == "Plane" and math.dist(q["centroid"][:2], T) < 1]; print("faces: A", at(A), "B", at(B), "tooth", tooth)
        def setup(con, reg):
            return {"analysis": "static", "material": steel, "part_solid": pr["part_solid"], "mating_parts": [{**m, "material": steel} for m in pr["mating_parts"]], "mesh": {"size_mm": 12, "refine": 1.5, "auto_passes": 0},
                    "regions": {**reg, "FOOT": {"faces": at(A)}, "CYLINDER": {"faces": at(B)}, "TOOTH": {"faces": tooth, "body": "BUCKET"}},
                    "bcs": [{"name": "A", "region": "FOOT", "dofs": [1, 2, 3, 4, 5], "coupling": "distributing"}, {"name": "B", "region": "CYLINDER", "dofs": [2], "coupling": "distributing"}],
                    "loads": [{"type": "distributed", "region": "TOOTH", "vector": [*P, 0]}], "connections": con,
                    "probes": {"tooth_ux": {"region": "TOOTH", "field": "U", "comp": "ux", "reduce": "mean"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
                    "convergence": {"probes": ["tooth_ux"], "tol_pct": 10}, "criteria": {"stress_probe": "vm", "sf_required": 1}}
        reg, con = {}, []  # the proposal, with every pair split into its two sides: one pin each
        for c in pr["connections"]:
            for s, k in (("L", 1), ("R", -1)):
                for q in "ab":
                    g = pr["regions"][c[q]]; reg[f"{c[q]}_{s}"] = {**g, "faces": [i for i in g["faces"] if k * faces[i]["centroid"][2] > 0]}
                con.append({"name": f"{c['name']}_{s}", "type": "pin", "a": f"{c['a']}_{s}", "b": f"{c['b']}_{s}", "dofs": [1, 2, 3] if s == "L" else [1, 2]})
        tries = {"two-pins": setup(con, reg), "one-pin": setup([{**{k: v for k, v in c.items() if k != "tol_mm"}, "type": "pin", "dofs": [1, 2, 3]} for c in pr["connections"]], pr["regions"]), "as-proposed": setup(pr["connections"], pr["regions"])}
        for n, su in tries.items():
            (out / f"{n}-setup.json").write_text(json.dumps(su, indent=1), encoding="utf-8"); e, s, _ = t.call("submit_job", part_id=pid, setup=su, reason=n); say(f"{n}-submit", s)
            if k := re.search(r"with confirm=(\d+)", s): e, s, _ = t.call("submit_job", part_id=pid, setup=su, reason=n, confirm=int(k.group(1))); say(f"{n}-submit-confirmed", s)  # the user says yes to the change
            if e: continue
            for _ in range(360):
                time.sleep(5); _, s, _ = t.call("job_status", part_id=pid)
                if not re.search(r"\b(running|queued|submitted|starting)\b", s.splitlines()[0]): break
            say(f"{n}-status", s); _, s, _ = t.call("job_results", part_id=pid); say(f"{n}-results", s)
            r = pd / "results.json"
            if r.exists(): (out / f"{n}-results.json").write_text(r.read_text(encoding="utf-8"), encoding="utf-8"); compare(json.loads(r.read_text(encoding="utf-8")), su)
    finally: srv.close()


def compare(R, su):
    """The table hand, solve, difference: both sides of a joint added up."""
    fi = R["levels"]["fine"]; cn = fi.get("connections") or {}; hand_, _, _ = statics(); got = {}
    for c in su["connections"]:
        if c["type"] != "pin" or c["name"] not in cn: continue
        body = lambda k: (su["regions"][c[k]].get("body") or "BOOM"); a, b = body("a"), body("b"); j = next(j for j, v in JOINTS.items() if set(v) == {a, b}); s = 1 if JOINTS[j][0] == a else -1
        v = next(iter(cn[c["name"]].values()))["force"]; got[j] = [x + s * y for x, y in zip(got.get(j, (0, 0, 0)), v)]
    for k in "AB":
        if k in (fi.get("reactions") or {}): got[k] = next(iter(fi["reactions"][k].values()))["force"]
    print("| Pin | Hand Fx, Fy (N) | Solve Fx, Fy, Fz (N) | Difference (% of the size) |\n|---|---|---|---|")
    for k, v in sorted(got.items()): h = hand_[k]; print(f"| {k} | {h[0]:.1f}, {h[1]:.1f} | {', '.join(f'{x:.1f}' for x in v)} | {100 * math.dist((*h, 0), v) / math.hypot(*h):.3f} |")
    left, top = {}, 0  # joints and loads of every body, forces and moments about the origin
    def add(b, F, M, at, s=1):
        X = lambda a, b_: [a[1] * b_[2] - a[2] * b_[1], a[2] * b_[0] - a[0] * b_[2], a[0] * b_[1] - a[1] * b_[0]]; left[b] = [x + s * y for x, y in zip(left.get(b, [0] * 6), [*F, *(m + c for m, c in zip(M, X(at, F)))])]
    for r in (next(iter(v.values())) for v in cn.values()):
        if "on_body" in r: top = max(top, math.hypot(*r["force"])); add(r["on_body"], r["force"], r["moment"], r["at"]); add(r["from_body"], r["force"], r["moment"], r["at"], -1)
    for v in (fi.get("reactions") or {}).values(): r = next(iter(v.values())); add("PART", r["force"], r["moment"], r["at"])
    add("BUCKET", [*P, 0], [0, 0, 0], [*T, 0])
    for b, v in left.items(): print(f"left over on {b}: {math.hypot(*v[:3]):.3g} N, {math.hypot(*v[3:]):.3g} N mm (largest joint {top:.0f} N)")
    print("equilibrium:", json.dumps(fi.get("equilibrium")), flush=True)


if __name__ == "__main__": {"hand": hand, "step": step, "run": run}[sys.argv[1]](*sys.argv[2:])
