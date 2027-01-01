"""Examples to start from: examples/<name>/ holds one small part per analysis, with its setup, two lines of text and the textbook answer.
  GET  /api/examples           the list, in the order to try them
  POST /api/examples/<name>    makes a new part of it, ready to solve: 201 {"part": id}
The part keeps example.json, so its report shows the textbook answer beside the result (report.py, known). The rocker arm of the live view is made by studio.py."""
import json, re, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent / "examples"
ROCKER = {"name": "rocker-arm", "title": "Rocker arm", "analysis": "static", "answers": [], "source": "",
          "text": ["A suspension rocker arm with dimensions to drag.", "Change a size and watch the stress follow."]}


def load(name): return json.loads((HERE / name / "example.json").read_text(encoding="utf-8"))


def listing():
    rows = [load(p.parent.name) for p in HERE.glob("*/example.json")]
    return [ROCKER] + [{k: r[k] for k in ("name", "title", "text", "analysis", "answers", "source")} for r in sorted(rows, key=lambda r: r["order"])]


def unchanged(pd, setup):
    """The part is still the example: same shape, material, supports and loads. After a change the textbook answer is not about it any more. (Mesh, probes and limits may change.)"""
    ex = pd / "example.json"
    if not ex.is_file() or not (src := HERE / str(json.loads(ex.read_text(encoding="utf-8")).get("name")) / "setup.json").is_file(): return False
    free, was = ("mesh", "probes", "regions", "criteria", "convergence"), json.loads(src.read_text(encoding="utf-8"))
    same = [{k: v for k, v in s.items() if k not in free} for s in (setup, was)]
    return same[0] == same[1] and all((setup.get("regions") or {}).get(k) == v for k, v in (was.get("regions") or {}).items()) and (pd / "cad" / "part.py").read_text(encoding="utf-8") == (src.parent / "cad" / "part.py").read_text(encoding="utf-8")


def make(name, con):
    """A new part from the example's files; a second one of the same name gets the next free id."""
    ex, setup = load(name), json.loads((HERE / name / "setup.json").read_text(encoding="utf-8"))
    n = name if not (con.PARTS / name).exists() else con.free_part_id(name)
    sf = (setup.get("criteria") or setup.get("fatigue") or {}).get("sf_required")
    code, r = con.create_part({"part": n, "title": ex["title"], "objective": " ".join(ex["text"]), "material": ex["material"], **({"sf_required": str(sf)} if sf else {})}, [])
    if code >= 400: return code, r
    pd = con.PARTS / n
    shutil.copytree(HERE / name, pd, dirs_exist_ok=True); con.export_step(n)
    return 201, {"part": n}


def route(h, method, u, con):
    if u.path == "/api/examples" and method == "GET": h.send(200, listing()); return True
    m = re.fullmatch(r"/api/examples/([a-z0-9-]+)", u.path)
    if not m or method != "POST" or m[1] == "rocker-arm": return False
    if not (HERE / m[1] / "example.json").is_file(): h.send(404, {"error": "There is no example with that name."})
    else: h.send(*make(m[1], con))
    return True
