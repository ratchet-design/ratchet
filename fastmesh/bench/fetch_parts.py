"""Download or build the parts of parts100.json into STORE/parts/<name>.step (STORE = $RATCHET_TESTPARTS or
~/ratchet-testparts). Run: pixi run --frozen --manifest-path <the app's pixi.toml> python -I fastmesh/bench/fetch_parts.py [--parts NAMES|CLASSES]
--update also writes sha256, bounding box, volume, faces and element sizes back into the json (after adding a part).

A part's "get" is {"url": .., "member": <name inside a zip>}, {"repo": <path>} or {"gen": <function in gen_parts.py>};
"solids" picks solids of the source by volume rank (default: all). Nothing downloaded is committed."""
import argparse, hashlib, io, json, os, sys, urllib.parse, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STORE = Path(os.environ.get("RATCHET_TESTPARTS") or Path.home() / "ratchet-testparts")
MAX_STORE = 3 * 1024 ** 3


def download(url):
    """The bytes of url, kept in a folder of their own."""
    d = STORE / "downloads" / hashlib.sha1(url.encode()).hexdigest()[:12]
    f = d / urllib.parse.unquote(url.rsplit("/", 1)[-1]).replace("\\", "_").replace("..", "_")
    if not f.exists():
        d.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "mesh-testparts/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read(MAX_STORE)
        f.with_suffix(f.suffix + ".part").write_bytes(data)
        f.with_suffix(f.suffix + ".part").replace(f)
    return f.read_bytes()


def source_file(p):
    """(path of the source STEP file or None, sha256 of the source or None) for a downloaded or repo part."""
    get = p["get"]
    if "repo" in get:
        data = (REPO / get["repo"]).read_bytes().replace(b"\r\n", b"\n")   # the same hash on every checkout
    else:
        data = download(get["url"])
        if "member" in get:   # one named member is read out of the zip; the archive is never unpacked
            data = zipfile.ZipFile(io.BytesIO(data)).read(get["member"])
    d = STORE / "source"
    d.mkdir(parents=True, exist_ok=True)
    f = d / (p["name"] + ".step")
    f.write_bytes(data)
    return f, hashlib.sha256(data).hexdigest()


def build(p):
    """Write STORE/parts/<name>.step; returns (solids, sha256 of the source; None for a generated part)."""
    from build123d import Compound, export_step, import_step
    if "gen" in p["get"]:
        sys.path.insert(0, str(HERE))
        import gen_parts
        r = gen_parts.PARTS[p["get"]["gen"]]()
        solids, sha = list(r if isinstance(r, list) else r.solids()), None
    else:
        src, sha = source_file(p)
        solids = sorted(import_step(str(src)).solids(), key=lambda s: -abs(s.volume))
        if "solids" in p:
            solids = [solids[i] for i in p["solids"]]
    if not solids:
        raise ValueError("no solid in the source")
    out = STORE / "parts" / (p["name"] + ".step")
    out.parent.mkdir(parents=True, exist_ok=True)
    export_step(solids[0] if len(solids) == 1 else Compound(solids), str(out))
    return solids, sha


def measure(p, solids):
    from build123d import Compound
    bb = Compound(solids).bounding_box()
    faces = [f for s in solids for f in s.faces()]
    types = {}
    for f in faces:
        types[f.geom_type.name.lower()] = types.get(f.geom_type.name.lower(), 0) + 1
    diag = bb.diagonal
    p.update(bodies=len(solids), bbox_mm=[float(f"{v:.6g}") for v in (bb.size.X, bb.size.Y, bb.size.Z)],
             volume_mm3=float(f"{sum(abs(s.volume) for s in solids):.8g}"), faces=len(faces),
             face_types=dict(sorted(types.items())))
    p.setdefault("size_preview_mm", float(f"{diag / 30:.3g}"))   # the app's default is diagonal / 30
    p.setdefault("size_fine_mm", float(f"{diag / 60:.3g}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=str(HERE / "parts100.json"))
    ap.add_argument("--parts", nargs="*", help="names or classes")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild parts that are already there")
    a = ap.parse_args()
    doc = json.loads(Path(a.list).read_text("utf-8"))
    failed = []
    for p in doc["parts"]:
        if a.parts and p["name"] not in a.parts and p["class"] not in a.parts:
            continue
        if not (a.force or a.update) and (STORE / "parts" / (p["name"] + ".step")).exists():
            continue
        try:
            solids, sha = build(p)
            if a.update:
                p["sha256"] = sha
                measure(p, solids)
            elif sha != p.get("sha256"):
                raise ValueError(f"source sha256 is {sha}, the list says {p.get('sha256')}")
            vol = sum(abs(s.volume) for s in solids)
            if abs(vol - p["volume_mm3"]) > 1e-4 * p["volume_mm3"]:
                raise ValueError(f"volume is {vol:.6g}, the list says {p['volume_mm3']}")
            print("ok  ", p["name"], flush=True)
        except Exception as e:
            (STORE / "parts" / (p["name"] + ".step")).unlink(missing_ok=True)
            failed.append(p["name"])
            print("FAIL", p["name"], f"{type(e).__name__}: {e}", flush=True)
    if a.update:
        lines = ",\n".join(" " + json.dumps(p) for p in doc["parts"])
        Path(a.list).write_text('{"parts": [\n' + lines + "\n]}\n", "utf-8", newline="\n")
    used = sum(f.stat().st_size for f in STORE.rglob("*") if f.is_file())
    print(f"{len(failed)} failed{': ' + ' '.join(failed) if failed else ''}; store {used / 1e9:.2f} GB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
