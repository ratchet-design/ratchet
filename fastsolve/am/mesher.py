"""STL -> layered voxel grid -> conforming C3D10 build mesh (baseplate, part layers, overhang supports).

Voxels are split into 5 tets with alternating parity on a doubled integer node grid, so corner and mid-edge nodes
of neighbouring voxels coincide by construction (conforming, no hanging nodes, no interior centre node).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .stl import STLMesh

__all__ = [
    "AMMesh",
    "voxelize",
    "voxelize_and_mesh",
    "mesh_from_voxels",
    "verify_positive_jacobians",
    "select_321_nodes",
    "column_hits",
    "grid_of",
    "C3D10_EDGES",
]

# C3D10 mid-edge nodes 4..9 sit on these corner pairs
C3D10_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))

# hex corners (x, y, z offsets) and the two alternating 5-tet splits
_CUBE = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
                 dtype=np.int64)
_TETS_EVEN = np.array([(0, 1, 2, 5), (0, 2, 3, 7), (0, 4, 5, 7), (2, 5, 6, 7), (0, 2, 5, 7)], dtype=np.int64)
_TETS_ODD = np.array([(0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)], dtype=np.int64)

GROUP_BASE, GROUP_PART, GROUP_SUPPORT = 1, 2, 3


@dataclass
class AMMesh:
    nodes: np.ndarray                      # (N, 3) float64, deck node id = row + 1 (build frame: plate top z = 0)
    elements: np.ndarray                   # (E, 10) int32 (int64 past 2^31 nodes), 1-based deck node ids, C3D10 order
    base_eids: np.ndarray                  # 1-based element ids of BASE
    layer_eids: list                       # layer_eids[k-1]: 1-based element ids of L{k}
    support_layer_eids: list               # support_layer_eids[k-1]: 1-based element ids of S{k} (maybe empty)
    nbot_nids: np.ndarray                  # 1-based node ids on the plate bottom z = -base_height
    part_node_mask: np.ndarray             # (N,) bool: node of a PART element
    support_321: tuple                     # ((na, (1, 2, 3)), (nb, dofs), (nc, (3,))), 1-based node ids
    origin: np.ndarray                     # (3,) corner of part voxel (0, 0, 0) in the build frame
    spacing: np.ndarray                    # (3,) dx, dy, dz
    z_shift: float                         # build frame = STL frame + (0, 0, z_shift)
    n_layers: int
    base_height: float
    part_voxel_grid: np.ndarray            # (nx, ny, n_layers) bool
    support_voxel_grid: np.ndarray         # (nx, ny, n_layers) bool
    elem_group: np.ndarray = None          # (E,) int8: 1 BASE, 2 PART, 3 SUPPORT
    elem_layer: np.ndarray = None          # (E,) int16 (int32 past 32767 layers): 0 for BASE, k for L{k} / S{k}
    part_voxel_ijk: np.ndarray = None      # (P, 3) int32 part voxel indices
    part_voxel_elems: np.ndarray = None    # (P, 5) int32 0-based element rows per part voxel
    info: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elems(self) -> int:
        return len(self.elements)

    @property
    def part_eids(self) -> np.ndarray:
        return np.concatenate([np.asarray(a, dtype=np.int64) for a in self.layer_eids]) if self.layer_eids else \
            np.zeros(0, dtype=np.int64)

    @property
    def support_eids(self) -> np.ndarray:
        arrs = [np.asarray(a, dtype=np.int64) for a in self.support_layer_eids]
        return np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.int64)

    @property
    def n_support_elems(self) -> int:
        return int(sum(len(a) for a in self.support_layer_eids))


# --- ray casting ------------------------------------------------------------------------------------------------------

def column_hits(tris, origin_xy, dx, dy, nx, ny, chunk=2_000_000):
    """Hits of vertical rays through the (jittered) column centres with triangles.

    tris: (F, 3, 3). Column (i, j) has centre origin + ((i + 0.5) dx + ex, (j + 0.5) dy + ey) with an irrational-like
    jitter so no ray passes through an edge or a vertex. Work is O(projected area) per triangle.
    Returns (col, z, tri) arrays with col = i * ny + j.
    """
    tris = np.asarray(tris, dtype=np.float64)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    ex, ey = 1.234567e-7 * dx, 2.345678e-7 * dy
    if len(tris) == 0:
        z = np.zeros(0)
        return np.zeros(0, dtype=np.int64), z, np.zeros(0, dtype=np.int64)
    x, y = tris[:, :, 0], tris[:, :, 1]
    i0 = np.ceil((x.min(1) - ox - ex) / dx - 0.5).astype(np.int64)
    i1 = np.floor((x.max(1) - ox - ex) / dx - 0.5).astype(np.int64)
    j0 = np.ceil((y.min(1) - oy - ey) / dy - 0.5).astype(np.int64)
    j1 = np.floor((y.max(1) - oy - ey) / dy - 0.5).astype(np.int64)
    i0, j0 = np.maximum(i0, 0), np.maximum(j0, 0)
    i1, j1 = np.minimum(i1, nx - 1), np.minimum(j1, ny - 1)
    wi, wj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    d = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    cnt = wi * wj
    cnt[np.abs(d) < 1e-300] = 0
    cols, zs, ts = [], [], []
    tri_ids = np.nonzero(cnt)[0]
    if len(tri_ids) == 0:
        z = np.zeros(0)
        return np.zeros(0, dtype=np.int64), z, np.zeros(0, dtype=np.int64)
    csum = np.cumsum(cnt[tri_ids])
    start = 0
    while start < len(tri_ids):
        base = csum[start - 1] if start else 0
        stop = int(np.searchsorted(csum, base + chunk, side="right"))
        stop = max(stop, start + 1)
        t_sel = tri_ids[start:stop]
        c = cnt[t_sel]
        t = np.repeat(t_sel, c)
        off = np.arange(len(t)) - np.repeat(np.cumsum(c) - c, c)
        ci = i0[t] + off // wj[t]
        cj = j0[t] + off % wj[t]
        px = ox + (ci + 0.5) * dx + ex
        py = oy + (cj + 0.5) * dy + ey
        X, Y = x[t], y[t]
        w0 = ((X[:, 1] - px) * (Y[:, 2] - py) - (X[:, 2] - px) * (Y[:, 1] - py)) / d[t]
        w1 = ((X[:, 2] - px) * (Y[:, 0] - py) - (X[:, 0] - px) * (Y[:, 2] - py)) / d[t]
        w2 = 1.0 - w0 - w1
        ok = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        Z = tris[t[ok], :, 2]
        zs.append(w0[ok] * Z[:, 0] + w1[ok] * Z[:, 1] + w2[ok] * Z[:, 2])
        cols.append(ci[ok] * ny + cj[ok])
        ts.append(t[ok])
        start = stop
    return np.concatenate(cols), np.concatenate(zs), np.concatenate(ts)


def _parity_fill(col, z, n_cols, zc):
    """inside[col, iz]: odd number of hits below the voxel centre zc[iz] in that column."""
    if len(z) == 0:
        return np.zeros((n_cols, len(zc)), dtype=bool)
    lo = min(z.min(), zc.min()) - 1.0
    span = max(z.max(), zc.max()) - lo + 1.0
    key = np.sort(col + 0.5 * (z - lo) / span)
    cq = np.repeat(np.arange(n_cols), len(zc))
    q = cq + 0.5 * (np.tile(zc, n_cols) - lo) / span
    below = np.searchsorted(key, q) - np.searchsorted(key, cq.astype(np.float64))
    return (below % 2 == 1).reshape(n_cols, len(zc))


def voxelize(stl: STLMesh, voxel_size=2.0, layer_thickness=None, n_layers=None, enable_supports=True,
             overhang_angle_deg=45.0, grid=None):
    """Layered voxel grid of a closed STL.

    Returns a dict: part (nx, ny, nl) bool, supports (nx, ny, nl) bool, origin (3,), spacing (3,), z_shift, n_layers.
    The build frame is the STL frame shifted so the lowest vertex sits on z = 0. grid (a dict with origin, spacing,
    shape and z_shift, e.g. from grid_of(mesh)) reuses a fixed voxel grid instead, so a slightly moved surface
    (a pre-warped STL) keeps the same voxel layout.
    """
    v = stl.vertices
    if grid is not None:
        z_shift = float(grid["z_shift"])
        tris = stl.triangles                       # fresh vertices[faces] array
        tris[:, :, 2] += z_shift
        ox, oy = (float(a) for a in grid["origin"][:2])
        dx, dy, dz = (float(a) for a in grid["spacing"])
        nx, ny, n_layers = (int(a) for a in grid["shape"])
        return _fill(stl, tris, ox, oy, dx, dy, dz, nx, ny, n_layers, z_shift, enable_supports, overhang_angle_deg)
    z_shift = -float(v[:, 2].min())
    tris = stl.triangles                           # fresh vertices[faces] array
    tris[:, :, 2] += z_shift
    vmin, vmax = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    height = float(vmax[2] - vmin[2])
    if n_layers is not None:
        n_layers = int(n_layers)
        dz = height / n_layers
    elif layer_thickness is not None:
        dz = float(layer_thickness)
        n_layers = max(1, int(np.ceil(height / dz - 1e-9)))
    else:
        raise ValueError("give n_layers or layer_thickness")
    vs = np.broadcast_to(np.asarray(voxel_size, dtype=np.float64), (2,))
    dx, dy = float(vs[0]), float(vs[1])
    lx, ly = float(vmax[0] - vmin[0]), float(vmax[1] - vmin[1])
    # n = round(l / d) cells centred on the box, not ceil(l / d): parity fill tests voxel centres only, and with
    # round() no cell centre inside the part falls outside the grid (the outer centres sit at least d / 4 beyond
    # the box), while each face lies within d / 4 of a grid line. ceil() pushes a face half a voxel off its grid line
    # as soon as l / d exceeds an integer, so a surface moved by microns (a pre-warped STL meshed on a fresh grid)
    # shifted the whole lattice by half a voxel; round() moves the jump to l / d = k + 1/2, where both cell counts
    # fit the box equally well.
    nx = max(1, int(np.floor(lx / dx + 0.5)))
    ny = max(1, int(np.floor(ly / dy + 0.5)))
    ox = float(vmin[0]) - 0.5 * (nx * dx - lx)
    oy = float(vmin[1]) - 0.5 * (ny * dy - ly)
    return _fill(stl, tris, ox, oy, dx, dy, dz, nx, ny, n_layers, z_shift, enable_supports, overhang_angle_deg)


def grid_of(mesh) -> dict:
    """The voxel grid of an AMMesh, for voxelize(..., grid=...)."""
    return {"origin": mesh.origin.copy(), "spacing": mesh.spacing.copy(), "shape": mesh.part_voxel_grid.shape,
            "z_shift": mesh.z_shift}


def _fill(stl, tris, ox, oy, dx, dy, dz, nx, ny, n_layers, z_shift, enable_supports, overhang_angle_deg):
    zc = (np.arange(n_layers) + 0.5) * dz
    col, zh, _ = column_hits(tris, (ox, oy), dx, dy, nx, ny)
    part = _parity_fill(col, zh, nx * ny, zc).reshape(nx, ny, n_layers)
    supports = np.zeros_like(part)
    n_overhang = 0
    if enable_supports:
        nrm = stl.normals
        cz = tris[:, :, 2].mean(1)
        over = (nrm[:, 2] < -np.sin(np.deg2rad(overhang_angle_deg))) & (cz > 0.25 * dz)
        n_overhang = int(over.sum())
        if n_overhang:
            ocol, oz, _ = column_hits(tris[over], (ox, oy), dx, dy, nx, ny)
            pflat = part.reshape(nx * ny, n_layers)
            sflat = supports.reshape(nx * ny, n_layers)
            iz_top = np.floor(oz / dz + 1e-6).astype(np.int64)
            ok0 = (iz_top >= 0) & (iz_top < n_layers)
            hit0 = np.zeros(len(ocol), dtype=bool)
            hit0[ok0] = pflat[ocol[ok0], iz_top[ok0]]
            ok1 = ~hit0 & (iz_top + 1 >= 0) & (iz_top + 1 < n_layers)
            hit1 = np.zeros(len(ocol), dtype=bool)
            hit1[ok1] = pflat[ocol[ok1], iz_top[ok1] + 1]
            p = np.where(hit0, iz_top, iz_top + 1)
            keep = (hit0 | hit1) & (p >= 1)
            c, zs = ocol[keep], p[keep] - 1
            keep = ~pflat[c, zs]
            # seed the empty voxel right under each overhang part voxel, then march down through the empty voxels
            # (none if the void is under half a layer); a column stops at the first part voxel below
            sflat[c[keep], zs[keep]] = True
            for iz in range(n_layers - 2, -1, -1):
                sflat[:, iz] |= sflat[:, iz + 1] & ~pflat[:, iz]
    return {
        "part": part, "supports": supports, "origin": np.array([ox, oy, 0.0]), "spacing": np.array([dx, dy, dz]),
        "z_shift": z_shift, "n_layers": n_layers, "n_overhang_tris": n_overhang,
    }


# --- C3D10 mesh -------------------------------------------------------------------------------------------------------

def _shape_derivs(L):
    """dN/dxi (10, 3) of the C3D10 at barycentric L (4,) with xi = (L2, L3, L4)."""
    dNdL = np.zeros((10, 4))
    for i in range(4):
        dNdL[i, i] = 4.0 * L[i] - 1.0
    for m, (a, b) in enumerate(C3D10_EDGES):
        dNdL[4 + m, a] = 4.0 * L[b]
        dNdL[4 + m, b] = 4.0 * L[a]
    return dNdL[:, 1:] - dNdL[:, :1]


def verify_positive_jacobians(nodes, elements, check_gauss=True):
    """Minimum Jacobian determinant over all C3D10 elements (corner det, plus the corner and 4 Gauss points of
    the quadratic map when check_gauss). Raises AssertionError if any is <= 0. Returns min det."""
    X = np.asarray(nodes, dtype=np.float64)[np.asarray(elements, dtype=np.int64) - 1]   # (E, 10, 3)
    det = np.linalg.det(np.stack([X[:, 1, :3] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1))
    mn = float(det.min()) if len(det) else np.inf
    if check_gauss and len(X):
        a, b = 0.58541019662496845, 0.13819660112501051
        pts = [np.array(p) for p in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
                                     (a, b, b, b), (b, a, b, b), (b, b, a, b), (b, b, b, a))]
        for L in pts:
            J = np.einsum("enk,nj->ekj", X, _shape_derivs(L))
            mn = min(mn, float(np.linalg.det(J).min()) / 1.0)
    assert mn > 0.0, f"non-positive C3D10 Jacobian: min det {mn:.3e}"
    return mn


def select_321_nodes(nodes, elements, part_eids, tol=1e-6):
    """3-2-1 kinematic support on the part's bottom plane: na nearest (min x, min y), nb farthest from na,
    nc maximizing the triangle area. Returns ((na, (1, 2, 3)), (nb, (2, 3) or (1, 3)), (nc, (3,))), 1-based."""
    nodes = np.asarray(nodes, dtype=np.float64)
    pe = np.asarray(part_eids, dtype=np.int64)
    nid = np.unique(np.asarray(elements)[pe - 1].ravel()).astype(np.int64)
    p = nodes[nid - 1]
    zmin = p[:, 2].min()
    on = np.abs(p[:, 2] - zmin) <= tol
    nid, p = nid[on], p[on]
    if len(nid) < 3:
        raise ValueError("fewer than 3 part nodes on the bottom plane")
    lo = p[:, :2].min(0)
    ia = int(np.argmin(np.linalg.norm(p[:, :2] - lo, axis=1)))
    ib = int(np.argmax(np.linalg.norm(p - p[ia], axis=1)))
    area = 0.5 * np.linalg.norm(np.cross(p - p[ia], p[ib] - p[ia]), axis=1)
    ic = int(np.argmax(area))
    assert area[ic] > 1e-12, "3-2-1 support nodes are collinear"
    d = p[ib] - p[ia]
    dofs_b = (2, 3) if abs(d[0]) >= abs(d[1]) else (1, 3)
    return ((int(nid[ia]), (1, 2, 3)), (int(nid[ib]), dofs_b), (int(nid[ic]), (3,)))


def _group_by_layer(eids, elem_group, elem_layer, group, nl):
    """[eids of group in layer k for k = 1..nl], ascending, in O(E log E) instead of nl boolean scans."""
    sel = np.flatnonzero(elem_group == group)
    lay = elem_layer[sel]
    order = np.argsort(lay, kind="stable")
    e, lay = eids[sel[order]], lay[order]
    cut = np.searchsorted(lay, np.arange(1, nl + 2))
    return [e[cut[k]:cut[k + 1]] for k in range(nl)]


def mesh_from_voxels(part, supports, origin, spacing, n_base_layers=2, base_height=None, base_margin=1,
                     z_shift=0.0, info=None) -> AMMesh:
    """C3D10 build mesh of a layered voxel grid on a baseplate.

    part / supports: (nx, ny, nl) bool, layer iz spans z in [iz dz, (iz + 1) dz] above origin[2] = 0.
    The baseplate (n_base_layers layers, z in [-base_height, 0]) covers the (part | supports) footprint bounding
    box grown by base_margin voxels.
    """
    part = np.asarray(part, dtype=bool)
    supports = np.asarray(supports, dtype=bool) & ~part
    nx, ny, nl = part.shape
    dx, dy, dz = (float(s) for s in spacing)
    nb = int(n_base_layers)
    if base_height is None:
        base_height = nb * dz
    base_height = float(base_height)
    m = int(base_margin)
    foot = (part | supports).any(axis=2)
    if not foot.any():
        raise ValueError("empty part: no voxel inside the STL")
    fi, fj = np.nonzero(foot)
    GX, GY, GZ = nx + 2 * m, ny + 2 * m, nb + nl
    vtype = np.zeros((GX, GY, GZ), dtype=np.int8)
    vtype[fi.min():fi.max() + 2 * m + 1, fj.min():fj.max() + 2 * m + 1, :nb] = GROUP_BASE
    vtype[m:m + nx, m:m + ny, nb:][supports] = GROUP_SUPPORT
    vtype[m:m + nx, m:m + ny, nb:][part] = GROUP_PART

    xs = origin[0] + (np.arange(GX + 1) - m) * dx
    ys = origin[1] + (np.arange(GY + 1) - m) * dy
    zs = np.concatenate([-base_height + np.arange(nb) * (base_height / max(nb, 1)), np.arange(nl + 1) * dz]) \
        if nb else np.arange(nl + 1) * dz

    def doubled(c):
        out = np.empty(2 * len(c) - 1)
        out[0::2] = c
        out[1::2] = 0.5 * (c[1:] + c[:-1])
        return out

    x2, y2, z2 = doubled(xs), doubled(ys), doubled(zs)
    GY2, GZ2 = len(y2), len(z2)

    vox = np.argwhere(vtype > 0)                                   # (V, 3), C order
    n_grid = len(x2) * GY2 * GZ2
    # flat doubled-grid indices; their sums (mid-edge nodes) stay below 2 n_grid
    idt = np.int32 if 2 * n_grid < 2 ** 31 - 1 else np.int64
    par = vox.sum(1) % 2
    if not all(np.all(np.diff(a) > 0) for a in (xs, ys, zs)):
        raise ValueError("voxel grid: spacing and base height must be positive")
    # every voxel is an axis-aligned box with positive extents: a tet's orientation is that of its unit-cube
    # template, so orient the two templates once instead of a determinant per tet
    tmpl = []
    for t in (_TETS_EVEN, _TETS_ODD):
        t = t.copy()
        C = _CUBE[t].astype(np.float64)
        neg = np.linalg.det(np.stack([C[:, 1] - C[:, 0], C[:, 2] - C[:, 0], C[:, 3] - C[:, 0]], axis=1)) < 0
        t[neg, 1], t[neg, 2] = t[neg, 2].copy(), t[neg, 1].copy()
        tmpl.append(t)
    # flat doubled-grid index of a point (a, b, c) is (a GY2 + b) GZ2 + c: linear, so a corner is the voxel's
    # flat corner plus the cube offset's flat index, without (E, 4, 3) coordinate temporaries
    cflat = ((2 * _CUBE[:, 0] * GY2 + 2 * _CUBE[:, 1]) * GZ2 + 2 * _CUBE[:, 2]).astype(idt)
    tf = cflat[np.stack(tmpl)]                                     # (2, 5, 4)
    vflat = ((2 * vox[:, 0] * GY2 + 2 * vox[:, 1]) * GZ2 + 2 * vox[:, 2]).astype(idt)
    cf = (vflat[:, None, None] + tf[par]).reshape(-1, 4)           # (E, 4) flat corner indices
    del vflat
    del par
    # corners have even doubled coordinates, so a mid-edge node is exactly (flat_a + flat_b) / 2
    flat = np.empty((len(cf), 10), dtype=idt)                     # (E, 10) flat doubled-grid node indices
    flat[:, :4] = cf
    for k, (a, b) in enumerate(C3D10_EDGES):
        np.add(cf[:, a], cf[:, b], out=flat[:, 4 + k])
        flat[:, 4 + k] //= 2
    del cf
    if n_grid <= 50_000_000:
        # dense used-node mask: same sorted node order as np.unique, in O(N)
        mask = np.zeros(n_grid, dtype=bool)
        mask[flat.ravel()] = True
        used = np.flatnonzero(mask)
        remap = np.cumsum(mask, dtype=np.int32)                    # n_grid <= 50M: fits int32
        del mask
        elements = remap[flat]                                     # 1-based, int32
        del remap
    else:
        used, inv = np.unique(flat.ravel(), return_inverse=True)
        elements = (inv.reshape(-1, 10) + 1).astype(np.int32 if len(used) < 2 ** 31 - 1 else np.int64)
        del inv
    del flat
    ui = used // (GY2 * GZ2)
    uj = (used // GZ2) % GY2
    uk = used % GZ2
    nodes = np.stack([x2[ui], y2[uj], z2[uk]], axis=1)

    vgroup = vtype[vox[:, 0], vox[:, 1], vox[:, 2]]
    elem_group = np.repeat(vgroup, 5).astype(np.int8)
    vlayer = np.where(vgroup == GROUP_BASE, 0, vox[:, 2] - nb + 1)
    elem_layer = np.repeat(vlayer, 5).astype(np.int16 if nl < 2 ** 15 else np.int32)
    eids = np.arange(1, len(elements) + 1, dtype=np.int64)
    base_eids = eids[elem_group == GROUP_BASE]
    layer_eids = _group_by_layer(eids, elem_group, elem_layer, GROUP_PART, nl)
    support_layer_eids = _group_by_layer(eids, elem_group, elem_layer, GROUP_SUPPORT, nl)
    nbot = np.nonzero(uk == 0)[0] + 1
    part_rows = np.nonzero(elem_group == GROUP_PART)[0]
    part_node_mask = np.zeros(len(nodes), dtype=bool)
    part_node_mask[elements[part_rows].ravel() - 1] = True

    pv = np.nonzero(vgroup == GROUP_PART)[0]
    part_ijk = (vox[pv] - np.array([m, m, nb])).astype(np.int32)
    edt = np.int32 if 5 * len(vox) < 2 ** 31 - 1 else np.int64
    part_elems = pv.astype(edt)[:, None] * 5 + np.arange(5, dtype=edt)[None]
    s321 = select_321_nodes(nodes, elements, part_rows + 1)
    return AMMesh(
        nodes=nodes, elements=elements, base_eids=base_eids, layer_eids=layer_eids,
        support_layer_eids=support_layer_eids, nbot_nids=nbot, part_node_mask=part_node_mask, support_321=s321,
        origin=np.asarray(origin, dtype=np.float64).copy(), spacing=np.array([dx, dy, dz]), z_shift=float(z_shift),
        n_layers=nl, base_height=base_height, part_voxel_grid=part.copy(), support_voxel_grid=supports.copy(),
        elem_group=elem_group, elem_layer=elem_layer, part_voxel_ijk=part_ijk,
        part_voxel_elems=part_elems, info=dict(info or {}, n_base_layers=nb, base_margin=m),
    )


def voxelize_and_mesh(stl: STLMesh, voxel_size=2.0, layer_thickness=None, n_layers=None, enable_supports=True,
                      overhang_angle_deg=45.0, n_base_layers=2, base_height=None, base_margin=1, grid=None) -> AMMesh:
    """Closed STL -> C3D10 AM build mesh (BASE, L1..LN, S1..SN) in the build frame (STL lifted onto z = 0).
    With neither n_layers nor layer_thickness the layer thickness is the voxel size."""
    if n_layers is None and layer_thickness is None:
        layer_thickness = float(np.broadcast_to(np.asarray(voxel_size, dtype=np.float64), (2,))[0])
    g = voxelize(stl, voxel_size, layer_thickness, n_layers, enable_supports, overhang_angle_deg, grid)
    return mesh_from_voxels(g["part"], g["supports"], g["origin"], g["spacing"], n_base_layers, base_height,
                            base_margin, g["z_shift"], info={"n_overhang_tris": g["n_overhang_tris"]})
