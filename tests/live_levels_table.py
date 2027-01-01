"""The tables of tests/live_levels.py: how far the live and the refined number were from the full Check, and whether the range each level names held the checked value.
  pixi run python tests/live_levels_table.py OUT_FOLDER [--json tests/reference/live_levels.json]
The page names no range: "checked peak at most 6 % above the refined one" held on 10 of 12 parts that were not used to choose it. The table still tries that rule (--refined, --live), where
no support, joint, point load or sharp corner is at the peak and the mesh is not too coarse there."""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
TOL = 0.5  # percent: a number that is lower than shown by less than this counts as the same


def pct(a, b): return None if a is None or not b else 100 * (a - b) / b


def level_stress(q, name=None):
    """The number a level is judged by: the stress of its verdict, else (a textbook example without a verdict) the probe `name`."""
    return q.get("stress") if name is None else (q.get("probes") or {}).get(name)


def rows(folder, trust, which="levels"):
    out = []
    for f in sorted(Path(folder).glob("*.json")):
        R = json.loads(f.read_text(encoding="utf-8"))
        for v in ("plain", "judged"):
            V = R.get(v) or {}; C = V.get("check") or {}; L = V.get(which) or {}
            if not C.get("levels") or not L.get("live"): continue
            P = (C["levels"].get("fine") or {}).get("probes") or {}; by = None if C.get("stress") is not None else next((k for k in ("vm_max", *P) if k in P and re.match(r"vm|sig|hoop|tau|s[xyz]{2}", k)), None); cs = C.get("stress") if by is None else P[by]
            if cs is None: continue
            c = {"part": R["part"].replace("_", "-"), "setup": "own" if R.get("example") else v, "checked": {"sf": C.get("sf"), "stress_MPa": cs, **({"probe": by} if by else {}), "move_mm": (C["levels"].get("fine", {}).get("probes") or {}).get("umax"), "mass_kg": C["mass_kg"], "settled": bool(C["converged"]), "nodes": C["levels"].get("fine", {}).get("nodes"), "change_pct": C.get("change_pct"), "stop": (C.get("passes") or {}).get("stop"), "s": C["s"], "note": C.get("note")}}
            for k in ("live", "refined"):
                q = L.get(k)
                if not q: c[k] = None; continue
                at = (q.get("page") or {}).get("place"); qs = level_stress(q, by); d = pct(cs, qs)
                c[k] = {"sf": q["sf"], "stress_MPa": qs, "move_mm": (q["probes"] or {}).get("umax"), "mass_kg": q["mass_kg"], "nodes": q["nodes"], "t_s": q["t_s"], "peak_at": at, "checked_higher_pct": None if d is None else round(d, 2), "move_pct": None if (m := pct(c["checked"]["move_mm"], (q["probes"] or {}).get("umax"))) is None else round(m, 2),
                        "too_coarse": bool(q.get("too_coarse")), "spread_pct": q.get("spread_pct"), "names_pct": (w := None if at or q.get("too_coarse") else trust[k]), "holds": None if w is None or d is None else bool(d <= w + TOL)}
            out.append(c)
    return out


def opened(folder):
    """What became of every STEP upload: did it open, how long to the first number, and the message where it stopped."""
    out = []
    for f in sorted(Path(folder).glob("*.json")):
        R = json.loads(f.read_text(encoding="utf-8")); o = R.get("open") or {}; c = R.get("cad") or {}
        if R.get("example"): continue
        F = (R.get("plain") or R.get("judged") or {}); L = F.get("first") or F.get("levels") or {}; live = L.get("live") or {}
        out.append({"part": R["part"].replace("_", "-"), "opened": bool(o.get("ok")), "open_s": o.get("s"), "faces": c.get("faces"), "solids": c.get("solids"), "live_s": live.get("t_s"), "refined_s": (L.get("refined") or {}).get("t_s"), "message": o.get("msg") if not o.get("ok") else L.get("error") or R.get("setup_error") or R.get("failed")})
    return out


def summary(T):
    out = {}
    for k in ("live", "refined"):
        q = [r for r in T if r.get(k)]; free = [r for r in q if not r[k]["peak_at"]]; rough = [r[k]["checked_higher_pct"] for r in free if r[k]["too_coarse"]]; named = [r for r in q if r[k]["names_pct"] is not None]; settled = [r for r in named if r["checked"]["settled"]]; e = sorted(r[k]["checked_higher_pct"] for r in free if not r[k]["too_coarse"])
        out[k] = {"compared": len(q), "peak_at_a_place_that_keeps_growing": len(q) - len(free), "says_too_coarse": len(rough), **({"too_coarse_checked_higher_pct": [min(rough), max(rough)]} if rough else {}), "names_a_range": len(named), "holds": sum(r[k]["holds"] for r in named), "settled": len(settled), "holds_settled": sum(r[k]["holds"] for r in settled),
                  **({"checked_higher_pct": {"lowest": e[0], "median": e[len(e) // 2], "p90": e[min(len(e) - 1, int(0.9 * len(e)))], "highest": e[-1]}} if e else {})}
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("folder"); a.add_argument("--which", default="levels3k", help="levels (an upload's own mesh) or levels3k (the mesh once a dimension has changed)"); a.add_argument("--json"); a.add_argument("--commit", help="the commit that was measured, for the file"); a.add_argument("--live", type=float); a.add_argument("--refined", type=float, default=6); o = a.parse_args()
    W = {"live": o.live, "refined": o.refined}; said = lambda q: q.get("peak_at") or ("too coarse" if q.get("too_coarse") else "no range" if q.get("names_pct") is None else "RANGE " + ("ok" if q["holds"] else "MISSED"))
    T = rows(o.folder, W, o.which)
    n = lambda x, p=4: "-" if x is None else f"{x:.{p}g}"
    print(f"{'part':28}{'setup':7}{'live':>9}{'refined':>9}{'checked':>9}{'live %':>8}{'ref %':>8}{'move %':>8}  settled  live at / refined at")
    for r in T: l, f, c = r["live"], r["refined"] or {}, r["checked"]; print(f"{r['part'][:27]:28}{r['setup']:7}{n(l['stress_MPa']):>9}{n(f.get('stress_MPa')):>9}{n(c['stress_MPa']):>9}{n(l['checked_higher_pct'], 3):>8}{n(f.get('checked_higher_pct'), 3):>8}{n(l['move_pct'], 3):>8}  {'yes' if c['settled'] else c['stop'] or 'no':8} {said(l)} / {said(f) if f else '-'}")
    print(json.dumps(summary(T), indent=1))
    O = opened(o.folder); print(f"{sum(x['opened'] for x in O)} of {len(O)} uploads opened, {sum(x['live_s'] is not None for x in O)} with a live number")
    for x in O:
        if x["message"]: print(f"  {x['part'][:27]:28}{x['solids']} solids: {str(x['message'])[:300]}")
    if o.json:
        both = {name: {"summary": summary(t), "parts": t} for name, w in (("first_mesh_of_an_upload", "levels"), ("mesh_after_a_change", "levels3k")) for t in [rows(o.folder, W, w)]}
        Path(o.json).write_text(json.dumps({"date": __import__("datetime").date.today().isoformat(), "commit": o.commit, "names_pct": W, **both, "uploads": O}, indent=1) + "\n", encoding="utf-8", newline="\n")
