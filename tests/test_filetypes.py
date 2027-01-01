"""filetypes: every refused kind gets one sentence; an IGES file (surfaces, mm or inch) becomes a STEP solid of the same size; a cut-off
or unreadable one is refused; the console's upload routes and the MCP import take IGES and build faces from it."""
import json, os, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp()); os.environ["PARTS_DIR"] = str(T / "parts")
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import filetypes
from build123d import Box, Cylinder, export_step, import_step
from OCP.IGESControl import IGESControl_Writer


def iges(shape, name, unit="MM"):
    w = IGESControl_Writer(unit, 0)  # surfaces, the common export
    w.AddShape(shape.wrapped); w.ComputeModel()
    assert w.Write(str(T / name))
    return (T / name).read_bytes()


def step_solid(data):
    (T / "back.step").write_bytes(data)
    s = import_step(str(T / "back.step"))
    b = s.bounding_box()
    return len(s.solids()), round(sum(x.volume for x in s.solids()), 1), [round(v, 3) for v in (b.size.X, b.size.Y, b.size.Z)]


block = Box(60, 20, 10) - Cylinder(3, 10)
want = (1, round(block.volume, 1), [60.0, 20.0, 10.0])
for unit in ("MM", "IN"):
    data = iges(block, f"block-{unit}.igs", unit)
    out, no = filetypes.as_step(data, f"block-{unit}.IGS")
    check(f"IGES {unit} surfaces become a solid of the same size", no is None and step_solid(out) == want and not con.step_error(out), no or step_solid(out))
data = iges(block, "block.igs")
out, no = filetypes.as_step(data)
check("IGES is known without a file name", no is None and step_solid(out) == want, no)
out, no = filetypes.as_step(iges(block.faces()[0], "face.igs"), "face.igs")
check("an open surface stays a surface, as a surface STEP does", no is None and b"MANIFOLD_SOLID_BREP" not in out and not con.step_error(out), no)
for name, bad, said in (("cut.igs", data[:len(data) // 2], "incomplete"), ("text.igs", b"hello\n" * 30, "not an IGES"),
                        ("junk.igs", b"".join(b"x".ljust(72) + s + b"      1\n" for s in (b"S", b"G", b"T")), "No surfaces or solids")):
    out, no = filetypes.as_step(bad, name)
    check(f"{name} is refused", out is None and said in (no or ""), no)

for name, said in (("a.stl", "triangle mesh"), ("a.3mf", "triangle mesh"), ("a.SLDPRT", "in SolidWorks choose"), ("a.ipt", "Inventor"), ("a.f3d", "Fusion"),
                   ("a.catpart", "CATIA"), ("bracket.prt.3", "Creo"), ("a.sat", "kernel"), ("a.dxf", "2D drawing"), ("a.pdf", "not a 3D shape"), ("a.fcstd", "FreeCAD"),
                   ("a.zip", "unzip it"), ("a.xyz", "Ratchet reads STEP")):
    no = filetypes.refused(name)
    check(f"{name}: one sentence", no and no.startswith(name) and said in no and no.endswith(".") and "\n" not in no, no)
check("STEP and IGES names are not refused", not any(filetypes.refused(f"a{e}") for e in filetypes.CAD))
binary_stl = bytes(80) + (2).to_bytes(4, "little") + bytes(100)
for data_, said in ((b"solid a\n facet normal 0 0 1\n", "mesh"), (binary_stl, "mesh"), (b"PK\x03\x04....", "zip"), (b"%PDF-1.7", "not a 3D"), (b"\x89PNG\r\n", "not a 3D")):
    no = filetypes.refused("", data_)
    check(f"no name, bytes say {said}", no and no.startswith("This file is") and said in no, no)
from build123d import export_brep
import gzip, io, zipfile
export_brep(block, str(T / "block.brep")); brep = (T / "block.brep").read_bytes()
out, no = filetypes.as_step(brep, "block.brep"); check("BREP becomes the same solid", no is None and step_solid(out) == want and not con.step_error(out), no)
out, no = filetypes.as_step(b"junk", "a.brp"); check("a BREP that is none is refused", out is None and "not a BREP" in no, no)
def zipped(*L):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z: [z.writestr(n, d) for n, d in L]
    return b.getvalue()
step = (APP / "console" / "static" / "sample-block.step").read_bytes()
check("a zip with one STEP file opens", filetypes.as_step(zipped(("x/a.stp", step), ("read.txt", b"hi")), "a.zip") == (step, None))
check(".stpz opens, zipped and gzipped", all(filetypes.as_step(d, "a.stpz") == (step, None) for d in (zipped(("a.stp", step)), gzip.compress(step))))
check("two files, none and a damaged zip are refused", [filetypes.as_step(d, "a.zip")[1] for d in (zipped(("a.stp", step), ("b.stp", step)), zipped(("a.txt", b"x")), b"PK\x03\x04junk")] == ["The zip holds 2 CAD files. Unzip it and open them.", "The zip holds no STEP, IGES or BREP file.", "The packed file is damaged or has a password. Unpack it first."])
check("STEP passes through untouched", filetypes.as_step(step, "a.step") == (step, None) and filetypes.as_step(step) == (step, None))
check("a STEP named .stl is refused by its name", filetypes.as_step(step, "a.stl")[0] is None)

# --- console routes
con.log = lambda *a: None
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def post(path, data, ctype="application/octet-stream"):
    req = urllib.request.Request(BASE + path, data=data, method="POST", headers={"Origin": BASE, "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=600) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())


def form(fields, files):
    cut = "xxBOUNDxx"
    body = b"".join(f'--{cut}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
    body += b"".join(f'--{cut}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + d + b"\r\n" for k, fn, d in files)
    return body + f"--{cut}--\r\n".encode(), f"multipart/form-data; boundary={cut}"


code, r = post("/api/parts", *form({"part": "igespart", "title": "IGES part", "objective": "hold 1 kN"}, [("part_model", "block.igs", data)]))
pd = con.PARTS / "igespart"


def built():  # the STEP build (faces, 3D view) runs behind the reply
    if t := con.STEP_JOBS.get("igespart"): t.join(600)


built()
faces = json.loads((pd / "cad" / "faces.json").read_text()) if (pd / "cad" / "faces.json").is_file() else []
check("new part from IGES: stored as STEP, faces built", code == 201 and step_solid((pd / "inputs" / "part.step").read_bytes()) == want and len(faces) == 7, (code, r, len(faces)))
code, r = post("/api/parts", *form({"part": "meshpart", "title": "Mesh", "objective": "x"}, [("part_model", "block.stl", binary_stl)]))
check("new part from a mesh: the sentence, nothing made", code == 400 and "triangle mesh" in r["errors"]["part_model"] and not (con.PARTS / "meshpart").exists(), r)
code, r = post("/api/parts/igespart/step?name=other.sldprt", b"\xd0\xcf\x11\xe0 solidworks")
check("raw upload with ?name=", code == 400 and "SolidWorks" in r["error"], r)
code, r = post("/api/parts/igespart/step", iges(Box(30, 20, 10), "small.igs"))
built()
check("raw IGES upload builds the part", code == 200 and step_solid((pd / "inputs" / "part.step").read_bytes())[1] == 6000.0, (code, r))
code, r = post("/api/parts/igespart/mating/PIN", iges(Box(5, 5, 5), "pin.igs"))
check("raw IGES mating upload", code == 200 and step_solid((pd / "inputs" / "PIN.step").read_bytes())[1] == 125.0, r)

# --- MCP import
import mcp_server as mcp
(T / "local.igs").write_bytes(data)
f, got = mcp.local_step(str(T / "local.igs"))
check("MCP import_step reads IGES", step_solid(got) == want)
(T / "local.stl").write_bytes(binary_stl)
try:
    mcp.local_step(str(T / "local.stl")); said = ""
except Exception as e:
    said = str(e)
check("MCP import_step names the mesh", "triangle mesh" in said, said)

srv.shutdown()
print(f"{len(FAIL)} failures"); sys.exit(1 if FAIL else 0)
