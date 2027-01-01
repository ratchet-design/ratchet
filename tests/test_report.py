"""The front of the report: units, the words for supports and loads, the tables, the title block and its routes, the pictures in other units.
python tests/test_report.py"""
import json, os, shutil, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp())
for k in ("RATCHET_UNITS", "RATCHET_COMPANY", "RATCHET_AUTHOR"): os.environ.pop(k, None)
os.environ["RATCHET_HOME"] = str(T / "home"); os.environ["PARTS_DIR"] = str(T / "parts"); os.environ["RATCHET_EXTERNAL_SOLVER"] = "off"
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import report, setuppic, units

# ---- units: by hand, 1 in = 25.4 mm, 1 lbf = 4.4482216 N, 1 ksi = 6.8947573 MPa
said = {(v, k, s): units.say(v, k, s) for v, k, s in ((25.4, "len", "inch"), (4.4482216, "force", "inch"), (6.8947573, "stress", "inch"), (6.8947573, "stress", "inch_psi"), (112.98483, "moment", "inch"), (0.45359237, "mass", "inch"), (100, "temp", "inch"), (276, "stress", "mm"))}
check("inch units", list(said.values()) == ["1 in", "1 lbf", "1 ksi", "1,000 psi", "1 lbf·in", "1 lb", "212 °F", "276 MPa"], said)
check("numbers", [units.num(x) for x in (12340.4, 0.0201349, 0, 1e-7, float("nan"))] == ["12,340", "0.02013", "0", "1.000e-07", "–"] and units.factor(1.5) == "1.50", [units.num(x) for x in (12340.4, 0.0201349, 0, 1e-7)])

# ---- supports and loads in words
end = lambda x: {"plane": {"at": x, "axis": "x"}}
push, press = lambda z: {"region": "TIP", "type": "force", "vector": [0, 0, z]}, lambda r, p: {"region": r, "type": "pressure", "p_MPa": p}
su = {"bcs": [{"dofs": [1, 2, 3], "region": "ROOT"}], "regions": {"ROOT": end(0), "TIP": end(20)},
      "steps": [{"name": "push", "loads": [push(-200), press("ROOT", 0)]}, {"name": "pull", "loads": [push(-500), press("TIP", 2)]}]}
m = [(x["tag"], x["what"], x["where"], x["cases"]) for x in setuppic.marks(su)]
check("marks: the same force in two cases is one, a load of 0 is none", m == [("S1", "Fixed", "X = 0 mm", []), ("L1", "Force up to 500 N, -Z", "X = 20 mm", ["push", "pull"]), ("L2", "Pressure 2 MPa", "X = 20 mm", ["pull"])], m)
su["probes"] = {"a": {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean"}, "b": {"region": {"box": {"x": [2, 20]}}, "field": "S", "comp": "mises", "reduce": "max"}, "c": {"region": "ALL", "field": "Q"}}
w = [setuppic.measured(n, su, "inch") for n in su["probes"]]; check("probes in words", w == ["Average Z displacement, X = 0.7874 in", "Highest von Mises stress, the zone X 0.07874 to 0.7874 in", "c"], w)
fr = {"analysis": "frame", "frame": {"nodes": {"A": [0, 0, 0], "B": [0, 0, 500]}, "members": [{"name": "AB", "a": "A", "b": "B", "section": "S"}], "supports": [{"node": "A", "dofs": [1, 2, 3, 4, 5, 6]}], "loads": [{"node": "B", "force": [500, 0, 0]}]}}
m = [(x["tag"], x["what"], x["where"]) for x in setuppic.marks(fr, "inch")]
check("marks of a frame", m == [("S1", "Fixed, no rotation", "node A"), ("L1", "Force 112.4 lbf, +X", "node B")], m)

# ---- the routes, on the solved sample part
P = T / "parts" / "demo"; shutil.copytree(APP / "console" / "fixtures" / "demo-part", P); shutil.copytree(P, T / "parts" / "bare"); (T / "parts" / "bare" / "results.json").unlink()
con.log = lambda *a: None; con.PARTS = (T / "parts").resolve()
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def ask(path, body=None, origin=BASE):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers={"Origin": origin} if body is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=240) as r: code, d = r.status, r.read()
    except urllib.error.HTTPError as e: code, d = e.code, e.read()
    return code, (json.loads(d) if d[:1] == b"{" else d)


R = json.loads((P / "results.json").read_text(encoding="utf-8")); peak = R["sf"]["stress_MPa"]
code, d = ask("/api/parts/demo/report"); row = d["cases"]["rows"][0]
check("load case: load, peak, safety factor, deflection", code == 200 and d["units"] == "mm" and row[1] == "L1 Force 200 N, -Z on Tip (face 2)" and row[2] == units.fig3(peak) and row[3] == f"{R['sf']['value']:.2f}" and float(row[4]) > 0, d.get("cases"))
code, i = ask("/api/parts/demo/report?units=inch_psi"); irow = i["cases"]["rows"][0]
check("the same case in inch units", irow[1] == "L1 Force 44.96 lbf, -Z on Tip (face 2)" and abs(float(irow[2].replace(",", "")) / (peak * 145.0377) - 1) < 1e-3 and irow[3] == row[3] and abs(float(irow[4]) * 25.4 / float(row[4]) - 1) < 1e-3, irow)
check("supports, loads, limits and reactions are listed", [x["tag"] for x in d["setup"]["marks"]] == ["S1", "L1"] and {"Limits", "Forces at the supports"} <= {b["title"] for b in d["blocks"]} and d["sure"], d["blocks"])
force = next(b for b in d["blocks"] if b["title"] == "Forces at the supports")["rows"][0]
check("the support pushes back with 200 N", force[1:4] == ["0", "0", "200"], force)
check("a part without a result, an unknown part, an unknown unit", [ask(x)[0] for x in ("/api/parts/bare/report", "/api/parts/nope/report", "/api/parts/demo/report?units=furlong")] == [404, 404, 400], [ask(x)[0] for x in ("/api/parts/bare/report", "/api/parts/nope/report", "/api/parts/demo/report?units=furlong")])

code, t = ask("/api/parts/demo/report", {"company": "Example Works", "project": "Rig 7", "author": "Zoë Q.", "revision": "B", "date": "2026-01-31"})
check("title block: filled in once", code == 200 and [t["title"][k] for k in ("company", "project", "author", "revision", "date")] == ["Example Works", "Rig 7", "Zoë Q.", "B", "2026-01-31"] and json.loads((P / "title.json").read_text(encoding="utf-8")) == {"project": "Rig 7", "revision": "B", "date": "2026-01-31"}
      and json.loads((T / "home" / "settings.json").read_text(encoding="utf-8"))["company"] == "Example Works", t)
check("remarks: kept with their lines, and taken out again", ask("/api/parts/demo/report", {"remarks": "First.\r\nSecond."})[1]["title"]["remarks"] == "First.\nSecond." and ask("/api/parts/demo/report", {"remarks": 5})[0] == 400 and ask("/api/parts/demo/report", {"remarks": ""})[1]["title"]["remarks"] == "")
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="; OWN = "/api/parts/demo/report/own"
ask(OWN, {"data": PNG, "caption": "Test rig"}); ask(OWN, {"data": PNG, "caption": "Stress", "view": True}); code, o = ask(OWN, {"file": "1.png", "caption": " The  rig "})
check("own pictures: added, named, in the zip", code == 200 and o["own"] == [{"file": "1.png", "caption": "The rig", "old": False}, {"file": "2.png", "caption": "Stress", "old": False}] == ask("/api/parts/demo/report")[1]["own"] and "report-pics/1.png" in str(con.zip_files(P)).replace("\\", "/"), o)
check("own pictures: a view of an earlier result is marked", [p["old"] for p in report.own_pictures(P, {"levels": []})] == [False, True])
check("own pictures: wrong ones are refused", [ask(OWN, b)[0] for b in ({"data": "data:image/svg+xml;base64,PHN2Zz4="}, {"data": "data:image/png;base64,AAAA"}, {"remove": "../title.json"}, {})] == [400] * 4)
ask(OWN, {"remove": "1.png"}); check("own pictures: taken out", ask(OWN, {"remove": "2.png"})[1] == {"own": []} and not [*(P / "report-pics").iterdir()])
code, o = ask("/api/parts/demo/report", {"logo": PNG}); check("logo: kept beside the settings, for every part", code == 200 and o["title"]["logo"].startswith("/api/report/logo?") and (T / "home" / "logo.png").is_file())
real, busy = Path.read_bytes, [2]
def refused(f):
    if f.name == "logo.png" and busy[0]: busy[0] -= 1; raise PermissionError(13, "Permission denied")
    return real(f)
Path.read_bytes = refused
try: check("a picture that is just being written is read again", ask(o["title"]["logo"])[0] == 200 and busy[0] == 0)
finally: Path.read_bytes = real
check("logo: refused, then taken out", ask("/api/parts/demo/report", {"logo": "data:text/html;base64,AAAA"})[0] == 400 and (T / "home" / "logo.png").is_file() and ask("/api/parts/demo/report", {"logo": ""})[1]["title"]["logo"] == "" and not (T / "home" / "logo.png").exists())
check("title block: emptied again", ask("/api/parts/demo/report", {"revision": "", "author": ""})[1]["title"]["revision"] == "" and ask("/api/parts/demo/report")[1]["title"]["author"] == "" and ask("/api/parts/demo/report")[1]["title"]["company"] == "Example Works")
check("title block: wrong values are refused", [ask("/api/parts/demo/report", b)[0] for b in ({"date": "today"}, {"company": "x" * 81}, {"author": "a\nb"}, {"mass": 1}, {})] == [400] * 5)
check("another site cannot fill it in", ask("/api/parts/demo/report", {"revision": "X"}, origin="http://example.com")[0] == 403)
check("the zip of the part holds it", "title.json" in [n for _, n in con.zip_files(P)])

import events, time
events.change(P, "user", params={"f3": 6}, what="R3 at face 3 3 -> 6 mm"); old = ask("/api/parts/demo/report")[1]; time.sleep(1.2); (P / "results.json").touch(); new = ask("/api/parts/demo/report")[1]; named = lambda d: [b["rows"] for b in d["blocks"] if b["title"] == "What was changed on the shape"]
check("the report names the step and the sizes it was solved for, and no step for a result of another shape", new["title"]["step"] == "1, R3 at face 3 3 → 6 mm" and named(new) == [[["1", "R3 at face 3 3 → 6 mm"]]] and old["title"]["step"] == "" and named(old) == [], (new["title"], named(new), old["title"]["step"]))

R2 = json.loads(json.dumps(R)); R2["sf"] = None; (P / "results.json").write_text(json.dumps(R2), encoding="utf-8"); row = ask("/api/parts/demo/report")[1]["cases"]; (P / "results.json").write_text(json.dumps(R), encoding="utf-8")
check("a material without a yield strength still shows its peak stress, and no empty safety factor column", len(row["columns"]) == 4 and "older" not in row["note"] and row["rows"][0][2] != "–", row)
old = (P / "pics" / "fine-mises.png").read_bytes(); code, png = ask("/api/parts/demo/report/pics/inch/fine-mises.png")
check("a result picture in inch units", code == 200 and png[:4] == b"\x89PNG" and png != old and (P / "pics" / "inch" / "fine-mises.png").exists() and (P / "pics" / "fine-mises.png").read_bytes() == old, code)
code, png = ask("/api/parts/demo/report/pics/mm/setup.png"); check("the picture of loads and supports", code == 200 and png[:4] == b"\x89PNG" and len(png) > 5000, code)
check("no such picture", [ask(f"/api/parts/demo/report/pics/{x}.png")[0] for x in ("mm/nope", "ell/setup")] == [404, 404], [ask(f"/api/parts/demo/report/pics/{x}.png")[0] for x in ("mm/nope", "ell/setup")])
F = T / "parts" / "bars"; F.mkdir(); (F / "setup.json").write_text(json.dumps(fr)); check("the picture of a frame", report.picture(F, "inch", "setup") == F / "pics" / "inch" / "setup.png")

class US: s = "inch_psi"; show = lambda self, v, k: units.show(v, k, self.s)
check("the numbers of faces stay as they are", [report.own_units(US(), t) for t in ("Finer mesh 25.4 mm on Faces 1, 2 -> 25.4 mm on Faces 1, 2, 50.8 mm on Faces 7, 8", "Finer mesh 25.4 mm on Faces 1, 2, 254 mm on Face 7")] == ["Finer mesh 1 in on Faces 1, 2 -> 1 in on Faces 1, 2, 2 in on Faces 7, 8", "Finer mesh 1 in on Faces 1, 2, 10 in on Face 7"])
check("every number of a sentence is in the chosen unit, lists and ranges too", [report.own_units(US(), t) for t in ("The Part gets 120 °C hot, at x, y, z = 0, -5, -5 mm.", "R 25.4 -> 50.8 mm", "X 0, Y -5, Z 254 mm", "40-50 mm, 1,000 N, 10 MPa, 2 mm²")]
      == ["The Part gets 248 °F hot, at x, y, z = 0, -0.1969, -0.1969 in.", "R 1 -> 2 in", "X 0, Y -0.1969, Z 10 in", "1.575-1.969 in, 224.8 lbf, 1,450 psi, 2 mm²"])

srv.shutdown(); shutil.rmtree(T, ignore_errors=True)
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
