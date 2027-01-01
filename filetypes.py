"""Which file can give a part its shape. STEP is stored as it is. IGES is read through the CAD kernel and written as STEP
before anything else sees it, so the checks, the face ids, the setup and the report are those of a STEP part. Every other
kind gets one sentence that says what it is and how to get a usable file out of the program that made it.

as_step(data, name) -> (bytes, None) for a file to put through the STEP checks, or (None, sentence) for a refused one.
The name may be empty (a raw upload, curl): the kind is then read from the bytes where they tell it.
"python filetypes.py in.igs out.step" is the conversion itself, in its own process: a kernel crash on a broken file must
not take the app down with it."""
import gzip, io, os, subprocess, sys, tempfile, zipfile, zlib
from pathlib import Path

IGES = (".igs", ".iges")
BREP = (".brep", ".brp")  # Open CASCADE: FreeCAD, CadQuery, build123d
PACKED = (".stpz", ".step.gz", ".stp.gz")  # a STEP file, zipped or gzipped
OTHER = (*IGES, *BREP, ".stpz", ".gz", ".zip")  # what is stored as another file than it came as
CAD = (".step", ".stp", *IGES, *BREP, ".stpz")  # what a part's shape can come from
MAX_BYTES = 50 * 1024 * 1024
CONVERT_S = 300

SAVE_STEP = "save it as STEP (.step) and use that file"
MESH = "a triangle mesh, without faces for supports and loads: export the part from your CAD as STEP (.step)"
PICTURE = "a picture or document, not a 3D shape: export the part from your CAD as STEP (.step)"
DRAWING = "a 2D drawing, not a 3D shape: export the 3D part from your CAD as STEP (.step)"
KINDS = {  # suffix: what to do
    **dict.fromkeys((".stl", ".obj", ".3mf", ".ply", ".amf", ".glb", ".gltf", ".off", ".wrl"), MESH),
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".pdf", ".doc", ".docx"), PICTURE),
    **dict.fromkeys((".dwg", ".dxf", ".slddrw", ".idw"), DRAWING),
    **dict.fromkeys((".sldprt", ".sldasm"), "a SolidWorks file: in SolidWorks choose File > Save As, pick STEP (.step) and use that file"),
    **dict.fromkeys((".ipt", ".iam"), "an Inventor file: in Inventor choose File > Export > CAD Format, pick STEP and use that file"),
    **dict.fromkeys((".f3d", ".f3z"), "a Fusion file: in Fusion choose File > Export, pick STEP and use that file"),
    **dict.fromkeys((".catpart", ".catproduct"), "a CATIA file: in CATIA choose File > Save As, pick stp and use that file"),
    **dict.fromkeys((".prt", ".asm"), f"a Creo or NX part file: in that program {SAVE_STEP}"),
    **dict.fromkeys((".x_t", ".x_b", ".sat", ".sab"), f"a CAD kernel file: in your CAD program {SAVE_STEP}"),
    ".3dm": "a Rhino file: in Rhino choose File > Save As, pick STEP and use that file",
    ".fcstd": "a FreeCAD file: in FreeCAD select the body, choose File > Export, pick STEP and use that file",
    ".zip": "a zip file: unzip it and pick the .step file inside (a part exported from Ratchet comes back with Import)",
}


def sniff(data):
    """The suffix the bytes themselves show, or "" when they do not say."""
    head = data[:512]
    for magic, ext in ((b"PK\x03\x04", ".zip"), (b"%PDF", ".pdf"), (b"\x89PNG", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"AC10", ".dwg")):
        if head.startswith(magic):
            return ext
    if is_iges(data):
        return ".igs"
    if head.lstrip().startswith(b"solid") and b"facet" in head:
        return ".stl"
    if len(data) > 84 and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):  # binary STL: header, count, 50 bytes a triangle
        return ".stl"
    return ""


def is_iges(data):
    line = data[:200].split(b"\n", 1)[0].rstrip(b"\r")
    return len(line) >= 73 and line[72:73] == b"S" and line[73:80].strip().isdigit()


def refused(name, data=b""):
    """The sentence for a file that cannot give a part its shape, or None."""
    ext = Path(name).suffix.lower() if name else ""
    said = KINDS.get(ext) or (None if ext in CAD else KINDS.get(sniff(data)))
    shown = Path(name.replace("\\", "/")).name if name else "This file"
    if said:
        return f"{shown} is {said}."
    if ext and ext not in CAD and not ext[1:].isdigit():  # "bracket.prt.3" is how Creo numbers its saves
        return f"{shown}: Ratchet reads STEP, IGES and BREP files."
    if ext[1:].isdigit():
        return f"{shown} is a Creo part file: in that program {SAVE_STEP}."
    return None


def is_brep(data): return b"CASCADE Topology V" in data[:200]


def unpacked(data):
    """(bytes, name, None) of the one CAD file in a zip or gzip, or (None, "", why not). Never more than the size limit is unpacked."""
    try:
        if data[:2] == b"\x1f\x8b":
            with gzip.open(io.BytesIO(data)) as f: return f.read(MAX_BYTES + 1), "part.step", None
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            L = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith((".step", ".stp", *IGES, *BREP)) and not i.filename.startswith("__MACOSX")]
            if len(L) != 1: return None, "", f"The zip holds {len(L)} CAD files. Unzip it and open them." if L else "The zip holds no STEP, IGES or BREP file."
            with z.open(L[0]) as f: return f.read(MAX_BYTES + 1), L[0].filename.rsplit("/", 1)[-1], None
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError):
        return None, "", "The packed file is damaged or has a password. Unpack it first."


def as_step(data, name=""):
    """(bytes for the STEP checks, None), or (None, why not). A STEP file, and a file that says nothing about itself, pass
    through untouched: the STEP checks have their own sentences for them."""
    if len(data) > MAX_BYTES:
        return data, None  # "file too large" is the STEP checks' sentence
    if name.lower().endswith((".zip", *PACKED)) and data[:2] in (b"PK", b"\x1f\x8b"):
        data, name, no = unpacked(data)
        if no: return None, no
        if len(data) > MAX_BYTES: return None, "The packed file is larger than 50 MB."
    if no := refused(name, data):
        return None, no
    if is_brep(data): return converted(data, "in.brep", "BREP")
    if Path(name).suffix.lower() in BREP: return None, "This is not a BREP text file: export the part as STEP (.step) instead."
    if Path(name).suffix.lower() not in IGES and not is_iges(data):
        return data, None
    if not is_iges(data):
        return None, "This is not an IGES file: export it again, or use STEP (.step)."
    tail = [t for t in data[-400:].splitlines() if t.strip()]
    if not tail or tail[-1][72:73] != b"T":  # every complete IGES file ends with its terminate line
        return None, "This IGES file is incomplete: its end is missing. Export it again."
    return converted(data, "in.igs", "IGES")


def converted(data, src, kind):
    with tempfile.TemporaryDirectory(prefix="ratchet-iges-", ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / src).write_bytes(data)
        try:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), src, "out.step"], cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True,
                timeout=CONVERT_S, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except subprocess.TimeoutExpired:
            return None, f"This {kind} file took too long to read: export the part as STEP (.step) instead."
        out = Path(tmp) / "out.step"
        if not out.is_file():
            return None, f"No surfaces or solids could be read in this {kind} file: export the part as STEP (.step) instead."
        return out.read_bytes(), None


def convert(src, dst):
    """IGES -> STEP, in mm. An IGES file usually holds loose surfaces: they are sewn, and a closed set of them becomes a
    solid. Surfaces that do not close stay surfaces, as in a surface STEP (the shell setup takes those)."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.IGESControl import IGESControl_Reader
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    def each(shape, kind):
        e = TopExp_Explorer(shape, kind)
        while e.More():
            yield e.Current()
            e.Next()
    if src.endswith(".brep"):
        from OCP.BRepTools import BRepTools
        from OCP.TopoDS import TopoDS_Shape
        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, src, BRep_Builder()): return 1
    else:
        reader = IGESControl_Reader()
        if reader.ReadFile(src) != IFSelect_RetDone:
            return 1
        reader.TransferRoots()
        shape = reader.OneShape()
    if shape.IsNull() or not any(True for _ in each(shape, TopAbs_FACE)):
        return 1
    if not any(True for _ in each(shape, TopAbs_SOLID)):
        sew = BRepBuilderAPI_Sewing(0.01)  # mm: the gap IGES edges are commonly exported with
        for face in each(shape, TopAbs_FACE):
            sew.Add(face)
        sew.Perform()
        shape = sew.SewedShape()
        shells = [TopoDS.Shell(s) for s in each(shape, TopAbs_SHELL)]
        if shells and all(BRep_Tool.IsClosed_s(s) for s in shells):
            shape, build = TopoDS_Compound(), BRep_Builder()
            build.MakeCompound(shape)
            for s in shells:
                build.Add(shape, ShapeFix_Solid().SolidFromShell(s))
    writer = STEPControl_Writer()
    if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone or writer.Write(dst) != IFSelect_RetDone:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(convert(sys.argv[1], sys.argv[2]))
