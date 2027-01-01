"""fastsolve AM build decks: native *INHERENT STRAIN with a FSEIG001 sidecar, strain-free layer birth
(*MODEL CHANGE, ADD), overhang supports and the cut-off step.

Strain component order everywhere: [exx, eyy, ezz, exy, eyz, ezx] with tensor shear (exy = gamma_xy / 2).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mesher import AMMesh

__all__ = [
    "MaterialPreset",
    "MATERIALS",
    "get_material",
    "rotate_strain_xy",
    "write_fseig",
    "resolve_layer_strains",
    "layer_fseig_steps",
    "write_build_fseig",
    "DeckInfo",
    "generate_am_deck",
    "write_fsmesh",
    "read_fsmesh",
    "validate_plastic_curve",
    "parse_plastic_curve",
]

FSEIG_REC = np.dtype([("eid", "<i8"), ("e", "<f8", (6,))])


@dataclass(frozen=True)
class MaterialPreset:
    """E [MPa], nu, the default inherent strain and an optional J2 isotropic-hardening curve.

    plastic_curve: piecewise-linear (sigma_y [MPa], equivalent plastic strain) pairs, first row the initial yield
    (eps_p = 0), eps_p non-decreasing; written as *PLASTIC (HARDENING=ISOTROPIC) when a deck asks for plasticity.
    """
    name: str
    E: float              # MPa
    nu: float
    default_strain: tuple  # (exx, eyy, ezz, exy, eyz, ezx)
    plastic_curve: tuple = ()  # ((sigma_y MPa, eps_p), ...)


# Room-temperature as-built LPBF (no HIP / heat treatment) piecewise-linear isotropic hardening, (sigma_y [MPa],
# eps_p): the first row is the 0.2 % proof stress, the last row about the true stress at the uniform elongation.
# Ti6Al4V: martensitic alpha' (Rp0.2 ~ 1000, UTS ~ 1160 MPa); IN718: as-built, not aged (Rp0.2 ~ 750, UTS ~ 1050);
# SS316L: cellular sub-grain structure (Rp0.2 ~ 480, UTS ~ 680, strong work hardening); AlSi10Mg: as-built
# (Rp0.2 ~ 255, UTS ~ 400). Typical published mid-range values; replace with measured coupon curves for a real job.
MATERIALS = {
    "Ti6Al4V": MaterialPreset("Ti6Al4V", 114e3, 0.34, (-0.004, -0.004, -0.002, 0.0, 0.0, 0.0),
                              ((1000.0, 0.0), (1080.0, 0.01), (1130.0, 0.03), (1160.0, 0.08))),
    "IN718": MaterialPreset("IN718", 200e3, 0.29, (-0.0035, -0.0035, -0.0018, 0.0, 0.0, 0.0),
                            ((750.0, 0.0), (880.0, 0.02), (980.0, 0.06), (1050.0, 0.15))),
    "SS316L": MaterialPreset("SS316L", 193e3, 0.30, (-0.003, -0.003, -0.0015, 0.0, 0.0, 0.0),
                             ((480.0, 0.0), (540.0, 0.02), (610.0, 0.08), (680.0, 0.20))),
    "AlSi10Mg": MaterialPreset("AlSi10Mg", 70e3, 0.33, (-0.0025, -0.0025, -0.0012, 0.0, 0.0, 0.0),
                               ((255.0, 0.0), (320.0, 0.015), (370.0, 0.04), (400.0, 0.08))),
}


def validate_plastic_curve(curve) -> tuple:
    """Check a J2 hardening curve and return it as ((sigma_y, eps_p), ...) floats.

    Needs a non-empty sequence of (sigma_y, eps_p) pairs, all finite, sigma_y > 0, eps_p >= 0 and eps_p
    non-decreasing (the solver's *PLASTIC rules). Raises ValueError otherwise.
    """
    if curve is None or isinstance(curve, (str, bytes)):
        raise ValueError("plastic curve: a sequence of (sigma_y, eps_p) pairs")
    try:
        rows = [tuple(r) for r in curve]
    except TypeError:
        raise ValueError("plastic curve: a sequence of (sigma_y, eps_p) pairs") from None
    if not rows:
        raise ValueError("plastic curve: needs at least one (sigma_y, eps_p) row")
    out, prev = [], -math.inf
    for i, r in enumerate(rows):
        if len(r) != 2:
            raise ValueError(f"plastic curve row {i}: (sigma_y, eps_p), got {len(r)} values")
        try:
            sy, ep = float(r[0]), float(r[1])
        except (TypeError, ValueError):
            raise ValueError(f"plastic curve row {i}: non-numeric {r!r}") from None
        if not (math.isfinite(sy) and math.isfinite(ep)):
            raise ValueError(f"plastic curve row {i}: non-finite {r!r}")
        if sy <= 0.0:
            raise ValueError(f"plastic curve row {i}: sigma_y must be > 0, got {sy}")
        if ep < 0.0:
            raise ValueError(f"plastic curve row {i}: eps_p must be >= 0, got {ep}")
        if ep < prev:
            raise ValueError(f"plastic curve row {i}: eps_p must be non-decreasing ({ep} < {prev})")
        prev = ep
        out.append((sy, ep))
    return tuple(out)


def parse_plastic_curve(text: str) -> tuple:
    """CLI form of a hardening curve: "500:0,600:0.05" (sy:ep pairs, comma separated) or "500,0;600,0.05"
    (sy,ep pairs, semicolon separated). Returns validate_plastic_curve(...) of the pairs."""
    t = (text or "").strip()
    if not t:
        raise ValueError("plastic curve: empty")
    if ":" in t:
        pairs = [p.split(":") for p in t.replace(";", ",").split(",") if p.strip()]
    else:
        pairs = [p.split(",") for p in t.split(";") if p.strip()]
    try:
        rows = [tuple(float(v) for v in p if v.strip()) for p in pairs]
    except ValueError:
        raise ValueError(f"plastic curve {text!r}: use 'sy:ep,sy:ep' or 'sy,ep;sy,ep'") from None
    return validate_plastic_curve(rows)


def get_material(material) -> MaterialPreset:
    if isinstance(material, MaterialPreset):
        return material
    if isinstance(material, str):
        for k, v in MATERIALS.items():
            if k.lower() == material.lower():
                return v
        raise KeyError(f"unknown material {material!r}; presets: {', '.join(MATERIALS)}")
    raise TypeError("material: a MaterialPreset or a preset name")


def rotate_strain_xy(strain6, angle_deg) -> np.ndarray:
    """Rotate a strain tensor [exx, eyy, ezz, exy, eyz, ezx] (tensor shear) counter-clockwise about z."""
    e = np.asarray(strain6, dtype=np.float64)
    exx, eyy, ezz, exy, eyz, ezx = e
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([
        c * c * exx + s * s * eyy - 2.0 * s * c * exy,
        s * s * exx + c * c * eyy + 2.0 * s * c * exy,
        ezz,
        s * c * (exx - eyy) + (c * c - s * s) * exy,
        s * ezx + c * eyz,
        c * ezx - s * eyz,
    ])


def _fseig_step(st) -> np.ndarray:
    """One step of write_fseig's step_records as a FSEIG_REC array."""
    if isinstance(st, np.ndarray) and st.dtype == FSEIG_REC:
        return st
    if isinstance(st, tuple) and len(st) == 2 and np.ndim(st[0]) == 1 and np.ndim(st[1]) == 2:
        eids = np.asarray(st[0], dtype=np.int64)
        r = np.empty(len(eids), dtype=FSEIG_REC)
        r["eid"] = eids
        r["e"] = np.asarray(st[1], dtype=np.float64).reshape(len(eids), 6)
        return r
    rows = list(st)
    r = np.empty(len(rows), dtype=FSEIG_REC)
    if rows:
        eid_col, e_col = zip(*rows)
        r["eid"] = np.asarray(eid_col, dtype=np.int64)
        r["e"] = np.asarray(e_col, dtype=np.float64).reshape(len(rows), 6)
    return r


def write_fseig(path, step_records) -> Path:
    """FSEIG001 sidecar. step_records: one entry per step, each either a structured array of FSEIG_REC,
    a pair (eids (n,), strains (n, 6)), or a list of (eid, e6). Offsets/counts are in records.
    Steps are converted and written one at a time (the step table is filled in after the records)."""
    if not hasattr(step_records, "__len__"):
        step_records = list(step_records)
    ns = len(step_records)
    if not ns:
        raise ValueError("FSEIG001 needs at least one step")
    path = Path(path)
    cnt = np.zeros(ns, dtype="<u8")
    try:
        with open(path, "wb") as f:
            f.write(b"FSEIG001" + struct.pack("<II", ns, 0))
            f.seek(16 + 16 * ns)
            for k, st in enumerate(step_records):
                r = _fseig_step(st)
                if not np.isfinite(r["e"]).all():
                    raise ValueError("FSEIG001: non-finite strain")
                f.write(r.astype(FSEIG_REC, copy=False).tobytes())
                cnt[k] = len(r)
            table = np.empty((ns, 2), dtype="<u8")
            table[:, 1] = cnt
            table[:, 0] = np.cumsum(cnt) - cnt
            f.seek(16)
            f.write(table.tobytes())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _as6(e) -> np.ndarray:
    a = np.atleast_1d(np.asarray(e, dtype=np.float64)).ravel()
    if a.size == 1:
        return np.array([a[0], a[0], a[0], 0.0, 0.0, 0.0])
    if a.size == 3:
        return np.concatenate([a, np.zeros(3)])
    if a.size == 6:
        return a.copy()
    raise ValueError(f"inherent strain: 1, 3 or 6 values, got {a.size}")


def resolve_layer_strains(inherent_strain, n_layers, scan_rotation_deg=0.0):
    """(n_layers, 6) strain per layer (before support/zero handling).

    inherent_strain: scalar, 3- or 6-tuple, a callable k -> value (k = 1..n_layers), or an (n_layers, 3|6) array.
    Layer k is rotated by (k - 1) scan_rotation_deg about z.
    """
    if callable(inherent_strain):
        out = np.array([_as6(inherent_strain(k)) for k in range(1, n_layers + 1)])
    else:
        a = np.asarray(inherent_strain, dtype=np.float64)
        if a.ndim == 2:
            if a.shape[0] != n_layers:
                raise ValueError(f"per-layer strain: {a.shape[0]} rows for {n_layers} layers")
            out = np.array([_as6(r) for r in a])
        else:
            out = np.tile(_as6(a), (n_layers, 1))
    if scan_rotation_deg:
        out = np.array([rotate_strain_xy(out[k], k * scan_rotation_deg) for k in range(n_layers)])
    return out


class layer_fseig_steps:
    """One FSEIG001 step per layer k: the PART elements of L{k} with strain layer_strains[k-1] (supports: none).
    A lazy sequence (len, index, iterate) of (eids, strains): write_fseig streams it one layer at a time."""

    def __init__(self, mesh: AMMesh, layer_strains):
        self.layer_eids, self.layer_strains = mesh.layer_eids, layer_strains

    def __len__(self):
        return len(self.layer_eids)

    def __getitem__(self, k):
        if not 0 <= k < len(self):
            raise IndexError(k)
        eids = np.asarray(self.layer_eids[k], dtype=np.int64)
        return eids, np.tile(np.asarray(self.layer_strains[k], dtype=np.float64), (len(eids), 1))

    def __iter__(self):
        return (self[k] for k in range(len(self)))


def write_build_fseig(path, mesh: AMMesh, inherent_strain, scan_rotation_deg=0.0):
    ls = resolve_layer_strains(inherent_strain, mesh.n_layers, scan_rotation_deg)
    return write_fseig(path, layer_fseig_steps(mesh, ls)), ls


@dataclass
class DeckInfo:
    deck_path: Path
    fseig_path: Path
    n_steps: int
    as_built_step: int          # 1-based deck step after the last layer's strain
    cutoff_step: int            # 1-based cut-off step, or None
    n_nodes: int
    n_elems: int
    layer_strains: np.ndarray = None
    cutoff_mode: str = None
    step_kinds: list = None
    steps_per_layer: int = 1
    fsmesh_path: Path = None
    binary_mesh: bool = False
    plastic: bool = False
    plastic_curve: tuple = ()


_IDS_BLOCK = 12 * 4096                  # ids per string-building block of _ids


def _ids(ids, per=12):
    """ASCII id list, per ids a line. Arrays are formatted in blocks, so only one block of Python strings lives."""
    if isinstance(ids, np.ndarray):
        a = ids.astype(np.int64, copy=False).ravel()
        blk = max(per, _IDS_BLOCK // per * per)
        out = []
        for b0 in range(0, len(a), blk):
            s = list(map(str, a[b0:b0 + blk].tolist()))
            out.append("".join(", ".join(s[i:i + per]) + "\n" for i in range(0, len(s), per)))
        return "".join(out)
    s = [i if isinstance(i, str) else str(int(i)) for i in ids]
    return "".join(", ".join(s[i:i + per]) + "\n" for i in range(0, len(s), per))


def _mesh_sets(mesh: AMMesh):
    """(nsets, elsets, layer_names): (name, 1-based ids) in deck order, and the elset names born with layer k."""
    (na, _), (nb, _), (nc, _) = mesh.support_321
    nsets = [("NBOT", np.asarray(mesh.nbot_nids, dtype=np.int64)), ("NA", np.array([na], dtype=np.int64)),
             ("NB", np.array([nb], dtype=np.int64)), ("NC", np.array([nc], dtype=np.int64))]
    elsets = [("BASE", np.asarray(mesh.base_eids, dtype=np.int64))]
    layer_names = []
    for k in range(1, mesh.n_layers + 1):
        names = []
        le = np.asarray(mesh.layer_eids[k - 1], dtype=np.int64)
        if len(le):
            elsets.append((f"L{k}", le))
            names.append(f"L{k}")
        se = np.asarray(mesh.support_layer_eids[k - 1], dtype=np.int64)
        if len(se):
            elsets.append((f"S{k}", se))
            names.append(f"S{k}")
        layer_names.append(names)
    elsets.append(("PART", mesh.part_eids))
    if mesh.n_support_elems > 0:
        elsets.append(("SUPPORTS", mesh.support_eids))
    return nsets, elsets, layer_names


FSMESH_HEADER = struct.Struct("<8sIIQQII")      # magic, version, flags, n_nodes, n_elems, n_nsets, n_elsets (40 B)
FSMESH_SET = struct.Struct("<IQ")               # name length, id count
FSMESH_IMPLICIT_IDS = 1                         # flags bit0: node ids 1..N and element ids 1..E, not stored
FSMESH_I32_CONN = 2                             # flags bit1: connectivity as 10 E little-endian int32
FSMESH_I32_SETS = 4                             # flags bit2: NSET / ELSET ids as count little-endian int32
_FSMESH_FLAGS = FSMESH_IMPLICIT_IDS | FSMESH_I32_CONN | FSMESH_I32_SETS
_I32_MAX = 2 ** 31 - 1


def write_fsmesh(path, mesh: AMMesh, compact: bool = True) -> Path:
    """FSMESH01 little-endian binary mesh. Full layout: 40-byte header, int64 node ids, float64 xyz (N, 3), int64
    element ids, int64 C3D10 connectivity (E, 10), then the NSET and ELSET records (<IQ name length + count, ASCII
    upper-case name, int64 ids). Sets: NBOT, NA, NB, NC; BASE, L{k}, S{k} (non-empty), PART, SUPPORTS (if any).

    compact=True (the default) writes flags = 7 (same header, version 1) when the node and element counts fit int32:
    no node or element id arrays (ids are 1..N and 1..E, as AMMesh numbers them), int32 connectivity and set ids.
    Otherwise flags = 0 (the full int64 layout above)."""
    nsets, elsets, _ = _mesh_sets(mesh)
    nn, ne = mesh.n_nodes, mesh.n_elems
    flags = _FSMESH_FLAGS if compact and nn <= _I32_MAX and ne <= _I32_MAX else 0
    idt = "<i4" if flags & FSMESH_I32_CONN else "<i8"
    sdt = "<i4" if flags & FSMESH_I32_SETS else "<i8"
    path = Path(path)
    with open(path, "wb") as f:
        f.write(FSMESH_HEADER.pack(b"FSMESH01", 1, flags, nn, ne, len(nsets), len(elsets)))
        if not flags & FSMESH_IMPLICIT_IDS:
            f.write(np.arange(1, nn + 1, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(mesh.nodes, dtype="<f8").tobytes())
        if not flags & FSMESH_IMPLICIT_IDS:
            f.write(np.arange(1, ne + 1, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(mesh.elements, dtype=idt).tobytes())
        for name, ids in nsets + elsets:
            nb = name.upper().encode("ascii")
            ids = np.ascontiguousarray(ids, dtype=sdt)
            f.write(FSMESH_SET.pack(len(nb), len(ids)))
            f.write(nb)
            f.write(ids.tobytes())
    return path


def read_fsmesh(path) -> dict:
    """Parse a FSMESH01 file (flags 0 or any of the compact bits 1, 2, 4): dict with version, flags, node_ids,
    nodes (N, 3), elem_ids, elements (E, 10), nsets and elsets ({name: ids}, file order). Ids and connectivity
    keep the file's integer width (int64, or int32 under flags bit1 / bit2); implicit ids (bit0) are filled 1..N and
    1..E as int64."""
    b = Path(path).read_bytes()
    magic, ver, flags, nn, ne, nns, nes = FSMESH_HEADER.unpack_from(b, 0)
    if magic != b"FSMESH01":
        raise ValueError(f"{path}: not a FSMESH01 file")
    if ver != 1:
        raise ValueError(f"{path}: unsupported FSMESH01 version {ver}")
    if flags & ~_FSMESH_FLAGS:
        raise ValueError(f"{path}: unknown FSMESH01 flags {flags:#x}")
    o = FSMESH_HEADER.size

    def take(dtype, count, shape=None):
        nonlocal o
        a = np.frombuffer(b, dtype=dtype, count=count, offset=o)
        o += a.nbytes
        return a.reshape(shape) if shape else a

    implicit = bool(flags & FSMESH_IMPLICIT_IDS)
    sdt = "<i4" if flags & FSMESH_I32_SETS else "<i8"
    out = {"version": ver, "flags": flags}
    out["node_ids"] = np.arange(1, nn + 1, dtype=np.int64) if implicit else take("<i8", nn)
    out["nodes"] = take("<f8", 3 * nn, (nn, 3))
    out["elem_ids"] = np.arange(1, ne + 1, dtype=np.int64) if implicit else take("<i8", ne)
    out["elements"] = take("<i4" if flags & FSMESH_I32_CONN else "<i8", 10 * ne, (ne, 10))
    for key, n in (("nsets", nns), ("elsets", nes)):
        sets = {}
        for _ in range(n):
            ln, cnt = FSMESH_SET.unpack_from(b, o)
            o += FSMESH_SET.size
            name = b[o:o + ln].decode("ascii")
            o += ln
            sets[name] = take(sdt, cnt)
        out[key] = sets
    if o != len(b):
        raise ValueError(f"{path}: {len(b) - o} trailing bytes")
    return out


_CHUNK = 1 << 16


def _write_nodes(f, nodes):
    rows = nodes.tolist()
    for s in range(0, len(rows), _CHUNK):
        f.write("".join([f"{i}, {x:.12g}, {y:.12g}, {z:.12g}\n"
                         for i, (x, y, z) in enumerate(rows[s:s + _CHUNK], start=s + 1)]))


def _write_elements(f, elements):
    rows = elements.tolist()
    for s in range(0, len(rows), _CHUNK):
        f.write("".join([f"{e}, {c0}, {c1}, {c2}, {c3}, {c4}, {c5}, {c6}, {c7}, {c8}, {c9}\n"
                         for e, (c0, c1, c2, c3, c4, c5, c6, c7, c8, c9)
                         in enumerate(rows[s:s + _CHUNK], start=s + 1)]))


def generate_am_deck(mesh: AMMesh, out_dir, material="Ti6Al4V", inherent_strain=None, scan_rotation_deg=0.0,
                     support_stiffness_fraction=0.10, cutoff=True,
                     cutoff_mode="base_and_supports", nlgeom=True, steps_per_layer=1,
                     binary_mesh=True, plastic=False, plastic_curve=None, plastic_supports=False,
                     plastic_base=False) -> DeckInfo:
    """Write job.inp + build.fseig (+ mesh.fsmesh with binary_mesh) for a layer-by-layer build of mesh in out_dir.

    Step 1 removes L2..LN (and S2..SN) and strains L1. Per layer k >= 2:

    * steps_per_layer=1 (default): one step that adds Lk, Sk and ramps the layer's strain
      (*INHERENT STRAIN, FILE=build.fseig, STEP=k, RAMP=YES). For a nonlinear model (nlgeom=True, or a *PLASTIC
      material with nlgeom=False) the addition is strain-free (*MODEL CHANGE, ADD), which captures the birth
      offsets at the step's first increment; a zero *CLOAD on the BIRTH_BP amplitude puts a breakpoint at
      t = 1e-7, so the birth sees only 1e-7 of the layer strain (parity with the 2-step form to ~1e-7 elastic; with
      *PLASTIC the newly born layer starts with zero plastic strain in both forms and the 1e-7 offset stays far
      below yield, so the two forms agree to the Newton tolerance: measured <= 1e-6 relative in U and nodal von
      Mises on the yielding SS316L L-bracket and cantilever, NLGEOM and small strain, see test_am_plastic_workflow).
      Strain-free birth (powder recoating: a new layer is born stress-free on the deformed part) needs a nonlinear
      model; a purely elastic small-strain deck (nlgeom=False, plastic=False) only allows ADD=WITH STRAIN, which is
      emitted instead (no breakpoint).
    * steps_per_layer=2 (legacy, ccx style): a strain-free birth step (ADD Lk, Sk), then a strain step.

    The optional cut-off step removes BASE and SUPPORTS and swaps the plate clamp for the 3-2-1 support
    ("base_and_supports"), or removes only SUPPORTS and keeps the plate clamp ("supports_only").
    binary_mesh (default) writes the nodes, elements and sets to mesh.fsmesh
    (FSMESH01) and references it with *MESH BINARY instead of the ASCII *NODE / *ELEMENT / *NSET / *ELSET blocks;
    binary_mesh=False writes the plain ASCII deck (for debugging or a ccx cross-check).

    Plasticity: plastic=True adds *PLASTIC (J2, isotropic hardening) to MPART with plastic_curve, or the preset's
    curve when plastic_curve is None; a given plastic_curve alone also switches plasticity on. MBASE and MSUP stay
    elastic unless plastic_base / plastic_supports (the support then gets the same curve, its E is still scaled).
    """
    if isinstance(steps_per_layer, bool) or steps_per_layer not in (1, 2):
        raise ValueError(f"steps_per_layer must be 1 or 2, got {steps_per_layer!r}")
    spl = int(steps_per_layer)
    if cutoff and cutoff_mode not in ("base_and_supports", "supports_only"):
        raise ValueError(f"cutoff_mode {cutoff_mode!r}")
    mat = get_material(material)
    if inherent_strain is None:
        inherent_strain = mat.default_strain
    use_plastic = bool(plastic) or plastic_curve is not None
    curve = ()
    if use_plastic:
        src = mat.plastic_curve if plastic_curve is None else plastic_curve
        if src is None or len(src) == 0:
            raise ValueError(f"plastic=True: material {mat.name!r} has no plastic_curve; pass plastic_curve")
        curve = validate_plastic_curve(src)
    is_nl = bool(nlgeom or use_plastic)
    pl_txt = "*PLASTIC\n" + "".join(f"{sy:.12g}, {ep:.12g}\n" for sy, ep in curve) if use_plastic else ""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nl = mesh.n_layers
    has_sup = mesh.n_support_elems > 0
    if cutoff and cutoff_mode == "supports_only" and not has_sup:
        raise ValueError("cutoff_mode='supports_only' needs SUPPORTS elements")
    fseig, ls = write_build_fseig(out_dir / "build.fseig", mesh, inherent_strain, scan_rotation_deg)
    E, nu = mat.E, mat.nu
    nsets, elsets, layer_names = _mesh_sets(mesh)
    deck = out_dir / "job.inp"
    fsmesh = None
    with open(deck, "w", buffering=1 << 20, newline="\n") as f:
        f.write("*HEADING\nfastsolve.am inherent-strain build\n")
        if binary_mesh:
            fsmesh = write_fsmesh(out_dir / "mesh.fsmesh", mesh)
            f.write(f"*MESH BINARY, FILE={fsmesh.name}\n")
        else:
            f.write("*NODE\n")
            _write_nodes(f, mesh.nodes)
            f.write("*ELEMENT, TYPE=C3D10\n")
            _write_elements(f, mesh.elements)
            for name, ids in nsets:
                f.write(f"*NSET, NSET={name}\n" + _ids(ids))
            for name, ids in elsets:
                f.write(f"*ELSET, ELSET={name}\n" + _ids(ids))
        f.write(f"*MATERIAL, NAME=MBASE\n*ELASTIC\n{E:.10g}, {nu:.10g}\n" + (pl_txt if plastic_base else ""))
        f.write(f"*MATERIAL, NAME=MPART\n*ELASTIC\n{E:.10g}, {nu:.10g}\n" + pl_txt)
        f.write("*SOLID SECTION, ELSET=BASE, MATERIAL=MBASE\n*SOLID SECTION, ELSET=PART, MATERIAL=MPART\n")
        if has_sup:
            f.write(f"*MATERIAL, NAME=MSUP\n*ELASTIC\n{support_stiffness_fraction * E:.10g}, {nu:.10g}\n"
                    + (pl_txt if plastic_supports else ""))
            f.write("*SOLID SECTION, ELSET=SUPPORTS, MATERIAL=MSUP\n")
        f.write("*BOUNDARY\nNBOT, 1, 3, 0.0\n")
        birth_bp = spl == 1 and is_nl and nl >= 2
        if birth_bp:
            f.write("*AMPLITUDE, NAME=BIRTH_BP\n0.0, 0.0, 1e-7, 0.0, 1.0, 1.0\n")

        nlg = ", NLGEOM" if nlgeom else ""
        head = f"*STEP{nlg}, INC=100\n*STATIC\n1.0, 1.0, 1e-5, 1.0\n"
        req = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        kinds = []
        later = [n for names in layer_names[1:] for n in names]
        s1 = head
        if later:
            s1 += "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + _ids(later)
        f.write(s1 + "*INHERENT STRAIN, FILE=build.fseig, STEP=1\n" + req)
        if spl == 2:
            kinds.append("strain:1")
            for k in range(2, nl + 1):
                if layer_names[k - 1]:
                    f.write(head + "*MODEL CHANGE, TYPE=ELEMENT, ADD\n" + _ids(layer_names[k - 1]) + req)
                else:
                    f.write(head + req)
                kinds.append(f"birth:{k}")
                f.write(head + f"*INHERENT STRAIN, FILE=build.fseig, STEP={k}\n" + req)
                kinds.append(f"strain:{k}")
        else:
            kinds.append("layer:1")
            head1 = f"*STEP{nlg}, INC=100\n*STATIC\n1.0, 1.0, 1e-9, 1.0\n"
            add = "*MODEL CHANGE, TYPE=ELEMENT, ADD\n" if is_nl else "*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN\n"
            anchor = int(mesh.nbot_nids[0]) if len(mesh.nbot_nids) else 1
            bp = f"*CLOAD, AMPLITUDE=BIRTH_BP\n{anchor}, 1, 0.0\n" if birth_bp else ""
            for k in range(2, nl + 1):
                t = head1
                if layer_names[k - 1]:
                    t += add + _ids(layer_names[k - 1])
                f.write(t + bp + f"*INHERENT STRAIN, FILE=build.fseig, STEP={k}, RAMP=YES\n" + req)
                kinds.append(f"layer:{k}")
        as_built = len(kinds)
        cut_step = None
        if cutoff:
            if cutoff_mode == "base_and_supports":
                rm = ["BASE"] + (["SUPPORTS"] if has_sup else [])
            else:
                rm = ["SUPPORTS"]
            txt = head + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + _ids(rm)
            if cutoff_mode == "base_and_supports":
                txt += "*BOUNDARY, OP=NEW\n" + "".join(
                    f"{n}, {d}, {d}, 0.0\n" for n, dofs in mesh.support_321 for d in dofs)
            f.write(txt + req)
            kinds.append("cutoff")
            cut_step = len(kinds)
    return DeckInfo(deck, fseig, len(kinds), as_built, cut_step, mesh.n_nodes, mesh.n_elems, ls,
                    cutoff_mode if cutoff else None, kinds, spl, fsmesh, bool(binary_mesh), use_plastic, curve)
