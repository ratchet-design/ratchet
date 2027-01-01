"""STL surface meshes: binary / ASCII reader and writer, plus closed analytic test parts.

Pure numpy. Vertices are deduplicated on read (quantized grid keys) so a closed part stays closed: every edge is
shared by exactly two triangles, which the voxelizer's ray parity relies on.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "STLMesh",
    "read_stl",
    "write_stl",
    "face_normals",
    "make_box_stl",
    "make_l_bracket_stl",
    "make_cantilever_stl",
    "make_sloped_wall_stl",
    "is_watertight",
]

_BIN_DTYPE = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals (v1 - v0) x (v2 - v0) per face; zero-area faces get (0, 0, 0)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return np.zeros((0, 3))
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    out = np.zeros_like(n)
    ok = ln > 0.0
    out[ok] = n[ok] / ln[ok, None]
    return out


def _face_dtype(n_vertices: int):
    return np.int32 if n_vertices < 2 ** 31 - 1 else np.int64


class STLMesh:
    """Triangle surface: vertices (V, 3) float64, faces (F, 3) int32 (int64 past 2^31 vertices) and unit face
    normals (F, 3), computed from the winding on first use unless given."""

    __slots__ = ("vertices", "faces", "_normals", "name")

    def __init__(self, vertices, faces, normals=None, name: str = "part"):
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(faces, dtype=_face_dtype(len(self.vertices))).reshape(-1, 3)
        self.name = name
        self._normals = None
        if normals is not None and len(normals) == len(self.faces):
            self._normals = np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)

    @property
    def normals(self) -> np.ndarray:
        if self._normals is None:
            self._normals = face_normals(self.vertices, self.faces)
        return self._normals

    def __repr__(self):
        return f"STLMesh(name={self.name!r}, vertices={len(self.vertices)}, faces={len(self.faces)})"

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    @property
    def bounds(self):
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def copy(self) -> "STLMesh":
        n = None if self._normals is None else self._normals.copy()
        return STLMesh(self.vertices.copy(), self.faces.copy(), n, self.name)

    def with_vertices(self, vertices) -> "STLMesh":
        """Same connectivity (the faces array is shared, not copied), new vertex positions (normals recomputed)."""
        return STLMesh(np.asarray(vertices, dtype=np.float64), self.faces, None, self.name)

    def volume(self) -> float:
        t = self.triangles
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def is_watertight(mesh: STLMesh) -> bool:
    """Every undirected edge is used exactly twice, once in each direction (closed, consistently oriented)."""
    f = mesh.faces
    if len(f) == 0:
        return False
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    if not np.all(cnt == 2):
        return False
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(dcnt == 1))


def _dedup(tris: np.ndarray, tol: float):
    """(F, 3, 3) triangle corners -> (vertices, faces) with vertices merged on a grid of size tol."""
    pts = tris.reshape(-1, 3)                                    # float32 (binary STL) or float64; no copy
    keys = np.empty(pts.shape, dtype=np.int64)
    for i in range(0, len(pts), 1 << 18):                        # float64 quotient in blocks (float32 input)
        keys[i:i + (1 << 18)] = np.round(pts[i:i + (1 << 18)].astype(np.float64) / tol)
    lo = keys.min(0) if len(keys) else np.zeros(3, dtype=np.int64)
    keys -= lo
    span = keys.max(0) + 1 if len(keys) else np.ones(3, dtype=np.int64)
    if float(span[0]) * float(span[1]) * float(span[2]) < 2.0 ** 62:
        # one packed int64 key per point: same lexicographic (x, y, z) order as np.unique(axis=0), 1-D sort
        k1 = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
        del keys
        _, first, inv = np.unique(k1, return_index=True, return_inverse=True)
    else:
        _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    verts = pts[first].astype(np.float64)
    faces = inv.reshape(-1, 3).astype(_face_dtype(len(verts)))
    return verts, faces


def _is_binary(data: bytes, size: int = None) -> bool:
    """data: the file, or at least its first 1024 bytes when size (the file length) is given."""
    size = len(data) if size is None else size
    if size < 84:
        return False
    n = struct.unpack_from("<I", data, 80)[0]
    size_ok = 84 + 50 * n == size
    if not data[:5].lower().startswith(b"solid"):
        return size_ok or b"facet" not in data[:1024].lower()
    # header starts with "solid": binary only if the size matches and there is no ASCII facet text
    return size_ok and b"facet normal" not in data[:1024].lower()


_FLOAT = rb"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
_VERTEX_RE = re.compile(rb"vertex\s+" + _FLOAT + rb"\s+" + _FLOAT + rb"\s+" + _FLOAT, re.IGNORECASE)
_NAME_RE = re.compile(rb"^\s*solid[ \t]*([^\r\n]*)", re.IGNORECASE)


def read_stl(path, dedup_tol: float = 1e-9) -> STLMesh:
    """Binary or ASCII STL -> STLMesh (deduplicated vertices; normals recomputed from the winding)."""
    path = Path(path)
    name = path.stem
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(1024)
    # _is_binary reads only the first 1024 bytes and the total size
    if _is_binary(head, size):
        n = struct.unpack_from("<I", head, 80)[0]
        rec = np.memmap(path, dtype=_BIN_DTYPE, mode="r", offset=84, shape=(n,)) if n else \
            np.zeros(0, dtype=_BIN_DTYPE)
        tris = np.ascontiguousarray(rec["v"])                    # (F, 3, 3) float32, the file's own values
        del rec
        data = head
        hdr = data[:80].rstrip(b"\x00 ").decode("ascii", "replace")
        if hdr.lower().startswith("solid"):
            hdr = hdr[5:].strip()
        name = hdr or name
    else:
        data = path.read_bytes()
        vals = np.array(_VERTEX_RE.findall(data), dtype=np.float64)
        if len(vals) == 0 or len(vals) % 3:
            raise ValueError(f"{path}: no complete ASCII STL facets")
        tris = vals.reshape(-1, 3, 3)
        m = _NAME_RE.match(data)
        if m and m.group(1).strip():
            name = m.group(1).strip().decode("ascii", "replace")
    verts, faces = _dedup(tris, dedup_tol)
    return STLMesh(verts, faces, None, name)


def write_stl(path, mesh: STLMesh, binary: bool = True) -> Path:
    """Write mesh; normals are recomputed from the vertex winding (zero-area faces get a zero normal)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = mesh.vertices[mesh.faces]
    nrm = face_normals(mesh.vertices, mesh.faces)
    if binary:
        rec = np.zeros(len(tris), dtype=_BIN_DTYPE)
        rec["n"] = nrm
        rec["v"] = tris
        header = f"fastsolve.am binary STL {mesh.name}".encode("ascii", "replace")[:80].ljust(80, b" ")
        with open(path, "wb") as f:
            f.write(header)
            f.write(struct.pack("<I", len(tris)))
            f.write(rec.tobytes())
    else:
        lines = [f"solid {mesh.name}\n"]
        for n, t in zip(nrm, tris):
            lines.append(f"  facet normal {n[0]:.9e} {n[1]:.9e} {n[2]:.9e}\n    outer loop\n")
            for v in t:
                lines.append(f"      vertex {v[0]:.12e} {v[1]:.12e} {v[2]:.12e}\n")
            lines.append("    endloop\n  endfacet\n")
        lines.append(f"endsolid {mesh.name}\n")
        path.write_text("".join(lines))
    return path


# --- closed analytic parts -------------------------------------------------------------------------------------------

def _breaks(knots, n_per):
    """Grid coordinates: each knot interval split into n_per[i] equal parts."""
    out = [np.linspace(knots[i], knots[i + 1], int(n_per[i]) + 1)[:-1] for i in range(len(knots) - 1)]
    out.append(np.array([knots[-1]], dtype=np.float64))
    return np.concatenate(out)


def _divisions(knots, subdivisions):
    lens = np.diff(np.asarray(knots, dtype=np.float64))
    lmin = lens.min()
    return [max(1, int(subdivisions)) * max(1, int(round(L / lmin))) for L in lens]


def _cell_solid_surface(xs, ys, zs, inside, name="part") -> STLMesh:
    """Boundary surface of a union of cells of the rectilinear grid xs x ys x zs (inside: (nx, ny, nz) bool).

    Every boundary cell face becomes two triangles wound for an outward normal. All corners sit on the shared
    grid, so the surface has no T-junctions and is closed.
    """
    xs, ys, zs = (np.asarray(a, dtype=np.float64) for a in (xs, ys, zs))
    nx, ny, nz = inside.shape
    pad = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
    pad[1:-1, 1:-1, 1:-1] = inside
    gx, gy, gz = nx + 1, ny + 1, nz + 1

    def vid(i, j, k):
        return (i * gy + j) * gz + k

    quads = []
    # (axis, direction): cell face between an inside cell and an outside neighbour
    for axis in range(3):
        for d in (-1, 1):
            nb = np.roll(pad, -d, axis=axis)[1:-1, 1:-1, 1:-1]
            ii, jj, kk = np.nonzero(inside & ~nb)
            if len(ii) == 0:
                continue
            # face plane index on the vertex grid
            f = [ii.copy(), jj.copy(), kk.copy()]
            if d > 0:
                f[axis] = f[axis] + 1
            a1, a2 = [a for a in range(3) if a != axis]
            c = []
            for o1, o2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                g = [f[0].copy(), f[1].copy(), f[2].copy()]
                g[a1] = g[a1] + o1
                g[a2] = g[a2] + o2
                c.append(vid(*g))
            c = np.stack(c, axis=1)
            # the corner loop winds about e_a1 x e_a2: flip it where that points into the part
            e1 = np.zeros(3)
            e1[a1] = 1.0
            e2 = np.zeros(3)
            e2[a2] = 1.0
            nrm = np.cross(e1, e2)[axis]
            if nrm * d < 0:
                c = c[:, ::-1]
            quads.append(c)
    q = np.concatenate(quads)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    used, inv = np.unique(tri.ravel(), return_inverse=True)
    return STLMesh(verts[used], inv.reshape(-1, 3), None, name)


def make_box_stl(lx, ly, lz, origin=(0.0, 0.0, 0.0), subdivisions=(1, 1, 1), name="box") -> STLMesh:
    """Closed axis-aligned box [origin, origin + (lx, ly, lz)] with subdivided faces."""
    s = np.broadcast_to(np.asarray(subdivisions, dtype=np.int64), (3,))
    o = np.asarray(origin, dtype=np.float64)
    xs = np.linspace(o[0], o[0] + lx, max(1, int(s[0])) + 1)
    ys = np.linspace(o[1], o[1] + ly, max(1, int(s[1])) + 1)
    zs = np.linspace(o[2], o[2] + lz, max(1, int(s[2])) + 1)
    return _cell_solid_surface(xs, ys, zs, np.ones((len(xs) - 1, len(ys) - 1, len(zs) - 1), dtype=bool), name)


def make_l_bracket_stl(base_x=8.0, total_x=24.0, width_y=8.0, base_z=6.0, total_z=12.0, subdivisions=1,
                       name="l_bracket") -> STLMesh:
    """Closed L-shaped part on z = 0: a pillar x in [0, base_x], z in [0, total_z] and an overhanging arm
    x in [base_x, total_x], z in [base_z, total_z] (its underside z = base_z is a horizontal ceiling)."""
    kx = [0.0, base_x, total_x]
    kz = [0.0, base_z, total_z]
    ky = [0.0, width_y]
    dx = _divisions(kx, subdivisions)
    dz = _divisions(kz, subdivisions)
    lref = min(base_x, total_x - base_x, base_z, total_z - base_z)
    dy = [max(1, int(subdivisions)) * max(1, int(round(width_y / lref)))]
    xs, ys, zs = _breaks(kx, dx), _breaks(ky, dy), _breaks(kz, dz)
    xc = 0.5 * (xs[1:] + xs[:-1])
    zc = 0.5 * (zs[1:] + zs[:-1])
    inside = (xc[:, None, None] < base_x) | (zc[None, None, :] > base_z)
    inside = np.broadcast_to(inside, (len(xc), len(ys) - 1, len(zc))).copy()
    return _cell_solid_surface(xs, ys, zs, inside, name)


def make_cantilever_stl(length=36.0, width=6.0, beam_height=4.0, teeth_height=4.0, anchor_length=6.0,
                        name="cantilever") -> STLMesh:
    """Closed outline of the calibration coupon (anchor pillar + arm, teeth left out): an L-bracket."""
    return make_l_bracket_stl(anchor_length, length, width, teeth_height, teeth_height + beam_height, 1, name)


def make_sloped_wall_stl(lx, ly, lz, overhang_deg, name="sloped_wall") -> STLMesh:
    """Closed parallelogram prism: base [0, lx] x [0, ly] on z = 0, top shifted by lz * tan(overhang_deg) in +x.

    The +x side face tilts overhang_deg from vertical and faces down (n_z = -sin(overhang_deg)); 0 deg is a
    vertical wall, 60 deg a strong overhang.
    """
    t = np.deg2rad(overhang_deg)
    s = lz * np.tan(t)
    v = np.array([
        [0, 0, 0], [lx, 0, 0], [lx, ly, 0], [0, ly, 0],
        [s, 0, lz], [lx + s, 0, lz], [lx + s, ly, lz], [s, ly, lz],
    ], dtype=np.float64)
    quads = [
        (0, 3, 2, 1),  # bottom (-z)
        (4, 5, 6, 7),  # top (+z)
        (0, 1, 5, 4),  # front (-y)
        (2, 3, 7, 6),  # back (+y)
        (1, 2, 6, 5),  # +x overhang face
        (0, 4, 7, 3),  # -x face
    ]
    f = []
    for a, b, c, d in quads:
        f += [(a, b, c), (a, c, d)]
    return STLMesh(v, np.array(f, dtype=np.int64), None, name)
