"""Native C++17 parallel kernels (loaded via ctypes) with exact pure-NumPy fallbacks.

Exports:
- NATIVE_AVAILABLE: bool
- get_threads()
- inverted_and_quality(X, conn_gmsh) -> (inv_bool (m,), q_float64 (m,))
- inverted_subset(X, conn_gmsh, idx) -> inv_bool (len(idx),)
- tet4_to_tet10(X4, conn4) -> (X10, conn10_gmsh, edge_keys, edge_pairs)
- boundary_faces(conn4, n_corners=None) -> (bf_el, bf_k, bf_c3)
- check_seams(X, node_idx=None, tol=1e-6) -> int
- mark_touching_nodes(conn_gmsh, target_node, near_mask) -> None
- format_equation_terms(nodes, dofs, coefs, first_idx=-1, ref=None) -> str
- format_cload_lines(nodes, dofs, vals) -> str
- pack_face_keys(tri_corners) -> int64 (k,)
"""
import atexit
import ctypes
import glob
import importlib.util
import os
import platform
import sys
import numpy as np
import weakref

# Node-coordinate buffers with spare rows: post_mesh appends its extra (reference) nodes in place instead of np.vstack-copying X
_X_ROOM = weakref.WeakValueDictionary()
X_ROOM_ROWS = 256


def x_with_room(n, rows=X_ROOM_ROWS):
    """(n, 3) float64 view of a fresh (n + rows, 3) buffer; post_mesh writes extra nodes into the spare rows."""
    b = np.empty((int(n) + int(rows), 3), dtype=np.float64)
    _X_ROOM[id(b)] = b
    return b[: int(n)]


def x_append_in_place(X, extra_xyz):
    """X plus extra rows without copying X when X came from x_with_room (single use); None otherwise."""
    b = getattr(X, "base", None)
    if b is None or _X_ROOM.get(id(b)) is not b or not X.flags.c_contiguous or X.ctypes.data != b.ctypes.data:
        return None
    n, e = len(X), len(extra_xyz)
    if n + e > len(b):
        return None
    del _X_ROOM[id(b)]
    b[n:n + e] = extra_xyz
    return b[:n + e]

# ---------------------------------------------------------------------------
# Constants matching app/engine.py (gmsh tet10 order)
# ---------------------------------------------------------------------------
FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))
OPP = (3, 2, 0, 1)
OPP_ARR = np.array(OPP, dtype=np.int64)
MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (2, 3): 8, (1, 3): 9}
FMID_GMSH = np.array([[4, 5, 6], [7, 9, 4], [9, 8, 5], [8, 7, 6]], dtype=np.int64)
GMSH2CCX = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8], dtype=np.int64)


def _build_dn_flat():
    a, b = 0.5854101966, 0.1381966011
    pts = (
        [np.eye(4)[i] for i in range(4)]
        + [(np.eye(4)[i] + np.eye(4)[j]) / 2.0 for i, j in MID]
        + [np.full(4, 0.25)]
        + [np.roll([a, b, b, b], i) for i in range(4)]
    )
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    out = np.zeros((len(pts), 10, 3), dtype=np.float64)
    for pi, L in enumerate(pts):
        for i in range(4):
            out[pi, i] = (4.0 * L[i] - 1.0) * dL[i]
        for (i, j), k in MID.items():
            out[pi, k] = 4.0 * (L[j] * dL[i] + L[i] * dL[j])
    return out.transpose(1, 0, 2).reshape(10, -1).copy(), len(pts)


_DN_FLAT, _N_JPTS = _build_dn_flat()


# ---------------------------------------------------------------------------
# Native DLL / SO loading
# ---------------------------------------------------------------------------
_LIB = None
NATIVE_AVAILABLE = False

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_VOID_PP = ctypes.POINTER(ctypes.c_void_p)


LOAD_NOTES = []  # one line per native library that is not in use; `load_note()` joins them for the mesh result note
_LOADED = {}


class _Lib(ctypes.CDLL):
    """A native library whose fm_* functions check fm_last_error() after each call.

    Every export catches its own C++ exceptions (native/fm_export.h FM_TRY / FM_CATCH), returns a neutral value and leaves a code:
    1 raises MemoryError, any other RuntimeError, so a failed call never passes for a result. A library without fm_last_error
    (built before it) is used as it is."""

    def __init__(self, path):
        self._last = None  # before CDLL.__init__: CDLL.__getattr__ would look it up as a symbol
        super().__init__(path)
        try:
            f = super().__getitem__("fm_last_error")
        except AttributeError:
            return
        f.restype, f.argtypes = ctypes.c_int, []
        self._last = f
        try:
            g = self.fm_state_free
            g.restype, g.argtypes = None, [ctypes.c_void_p]
        except AttributeError:
            pass

    def __getitem__(self, name):
        f = super().__getitem__(name)
        if self._last is not None and isinstance(name, str) and name.startswith("fm_") and name != "fm_last_error":
            f.errcheck = self._check
        return f

    def _check(self, result, func, args):
        e = self._last()
        if e:
            raise (MemoryError if e == 1 else RuntimeError)(f"{func.__name__}: the native call failed "
                                                          f"({'out of memory' if e == 1 else 'C++ exception'})")
        return result


class State(ctypes.c_void_p):
    """The state between a phase1 export and its phase2: byref(state) to phase1, state.take() to phase2.

    Freed by the library's fm_state_free when it never reaches phase2, because Python failed in between (no memory for the outputs,
    Ctrl+C) or chose not to go on. A phase function frees it itself when it fails (native/fm_export.h FmOwn)."""

    def __init__(self, lib):
        super().__init__()
        self._free = getattr(lib, "fm_state_free", None) if isinstance(lib, _Lib) and lib._last is not None else None

    def take(self):
        v, self.value = self.value, None
        return v

    def __del__(self):
        if self.value and self._free is not None:
            v, self.value = self.value, None
            try:
                self._free(v)
            except Exception:
                pass


def _io(a, what, *dtypes):
    """`a` itself, for an array a native call writes into (a copy would take the writes away): C-contiguous, writable, of one of
    `dtypes`. ValueError otherwise, before the call can write where it must not."""
    if not isinstance(a, np.ndarray) or a.dtype not in dtypes or not a.flags.c_contiguous or not a.flags.writeable:
        raise ValueError(f"{what}: needs a writable C-contiguous array of {'/'.join(np.dtype(d).name for d in dtypes)}, not "
                         f"{type(a).__name__}{'' if not isinstance(a, np.ndarray) else ' ' + a.dtype.name}")
    return a


def _cpu_note():
    """'' when this CPU runs x86-64-v3 code (AVX2, FMA, BMI2: the one target of native/build.py), else why not."""
    try:
        if os.name == "nt":
            pf = ctypes.windll.kernel32.IsProcessorFeaturePresent
            if not pf(40) and pf(39):  # PF_AVX2 / PF_AVX: only a Windows that knows these flags answers AVX without AVX2
                return "this CPU has no AVX2 (the libraries are built for x86-64-v3)"
        elif os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                flags = next((set(l.split(":", 1)[1].split()) for l in f if l.startswith("flags")), None)
            miss = sorted({"avx2", "fma", "bmi2"} - flags) if flags is not None else []
            if miss:
                return f"this CPU has no {' '.join(miss)} (the libraries are built for x86-64-v3)"
        elif sys.platform == "darwin" and platform.machine() == "x86_64":  # an old Intel Mac, or Rosetta before macOS 15
            has, size = ctypes.c_int(0), ctypes.c_size_t(4)
            if ctypes.CDLL(None).sysctlbyname(b"hw.optional.avx2_0", ctypes.byref(has), ctypes.byref(size), None, ctypes.c_size_t(0)) == 0 and not has.value:
                return "this CPU has no AVX2 (the libraries are built for x86-64-v3)"
    except Exception:
        pass
    return ""


def _find(stem):
    """The built library of native/<stem>.cpp, or None."""
    native = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native")
    if not os.path.exists(os.path.join(native, "build.py")):  # an installed copy has one library of each kind
        return next(iter(glob.glob(os.path.join(native, f"*{stem}_*"))), None)
    spec = importlib.util.spec_from_file_location("fastmesh_build", os.path.join(native, "build.py"))
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    p = build.lib_path(stem)  # a source tree: only a library of the current source counts
    return p if os.path.exists(p) else None


def load(stem):
    """ctypes library built from the current native/<stem>.cpp, or None (caller uses its numpy path).

    `pixi run --frozen build` in fastmesh/ makes it. None when FM_NO_NATIVE=1, when the source or the matching
    library is missing, or when it fails to load; the reason goes to LOAD_NOTES (and the mesh result note).
    One load per stem per process."""
    if stem in _LOADED:
        return _LOADED[stem]
    lib = None
    if os.environ.get("FM_NO_NATIVE") != "1":
        p = _find(stem)
        why = None
        if p is None:
            why = "not built (cd fastmesh && pixi run --frozen build)"
        elif _cpu_note():
            why = _cpu_note()
        else:
            try:
                lib = _Lib(p)
            except OSError as e:
                why = f"{os.path.basename(p)}: {type(e).__name__}: {e}"
        if why:
            LOAD_NOTES.append(f"native {stem} not loaded, numpy path: {why}")
            print(f"[fastmesh.kernels] {LOAD_NOTES[-1]}", file=sys.stderr, flush=True)
    _LOADED[stem] = lib
    return lib


def load_note():
    """'' or one string naming every native library that fell back (for the mesh result `note`)."""
    return "; ".join(LOAD_NOTES)


def _load_native():
    global _LIB, NATIVE_AVAILABLE
    if os.environ.get("FM_NO_NATIVE") == "1":
        return
    lib = load("fm_kernels")
    if lib is None:
        return
    try:

        lib.fm_get_threads.argtypes = []
        lib.fm_get_threads.restype = ctypes.c_int

        lib.fm_shutdown.argtypes = []
        lib.fm_shutdown.restype = None

        lib.fm_inverted_and_quality.argtypes = [_C_DBL_P, _C_I64_P, ctypes.c_int64, _C_U8_P, _C_DBL_P]
        lib.fm_inverted_and_quality.restype = None

        lib.fm_inverted_subset.argtypes = [_C_DBL_P, _C_I64_P, _C_I64_P, ctypes.c_int64, _C_U8_P]
        lib.fm_inverted_subset.restype = None

        lib.fm_tet4_to_tet10_phase1.argtypes = [_C_I64_P, ctypes.c_int64, ctypes.c_int64, _C_VOID_PP]
        lib.fm_tet4_to_tet10_phase1.restype = ctypes.c_int64

        lib.fm_tet4_to_tet10_phase2.argtypes = [
            ctypes.c_void_p, _C_DBL_P, _C_I64_P, _C_DBL_P, _C_I64_P, _C_I64_P, _C_I64_P
        ]
        lib.fm_tet4_to_tet10_phase2.restype = None

        lib.fm_boundary_faces_phase1.argtypes = [_C_I64_P, ctypes.c_int64, ctypes.c_int64, _C_VOID_PP]
        lib.fm_boundary_faces_phase1.restype = ctypes.c_int64

        lib.fm_boundary_faces_phase2.argtypes = [
            ctypes.c_void_p, _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P
        ]
        lib.fm_boundary_faces_phase2.restype = None

        lib.fm_check_seams.argtypes = [_C_DBL_P, _C_I64_P, ctypes.c_int64, ctypes.c_double]
        lib.fm_check_seams.restype = ctypes.c_int64

        lib.fm_mark_touching_nodes.argtypes = [_C_I64_P, ctypes.c_int64, ctypes.c_int64, _C_U8_P]
        lib.fm_mark_touching_nodes.restype = None

        lib.fm_format_equation_terms.argtypes = [
            _C_I64_P, _C_I32_P, _C_DBL_P, ctypes.c_int64, ctypes.c_int64,
            _C_I64_P, _C_I32_P, _C_DBL_P, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
        ]
        lib.fm_format_equation_terms.restype = ctypes.c_int64

        lib.fm_format_cload_lines.argtypes = [
            _C_I64_P, _C_I32_P, _C_DBL_P, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
        ]
        lib.fm_format_cload_lines.restype = ctypes.c_int64

        lib.fm_select_marked_mid.argtypes = [_C_I64_P, ctypes.c_int64, _C_U8_P, _C_I64_P]
        lib.fm_select_marked_mid.restype = ctypes.c_int64
        lib.fm_tet4_check_qual.argtypes = [_C_DBL_P, _C_I64_P, ctypes.c_int64, ctypes.c_double, _C_DBL_P]
        lib.fm_tet4_check_qual.restype = ctypes.c_int64
        lib.fm_update_midsides.argtypes = [_C_DBL_P, _C_I64_P, ctypes.c_int64, ctypes.c_int64]
        lib.fm_update_midsides.restype = None
        lib.fm_project_surf_batch.argtypes = [_C_DBL_P, _C_I32_P, ctypes.c_int64, ctypes.c_int, _C_DBL_P]
        lib.fm_project_surf_batch.restype = None
        lib.fm_pcg3_csr.argtypes = [
            ctypes.c_int64, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_double, ctypes.c_int,
        ]
        lib.fm_pcg3_csr.restype = ctypes.c_int
        lib.fm_pcg3_ssor_csr.argtypes = [
            ctypes.c_int64, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_double, ctypes.c_int, ctypes.c_double,
        ]
        lib.fm_pcg3_ssor_csr.restype = ctypes.c_int
        lib.fm_build_lap3d_phase1.argtypes = [
            _C_DBL_P, _C_I64_P, ctypes.c_int64, _C_I64_P, ctypes.c_int64, ctypes.c_int64,
            _C_I32_P, _C_I32_P, ctypes.c_int64, ctypes.c_int64, _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_build_lap3d_phase1.restype = ctypes.c_int64
        lib.fm_build_lap3d_phase2.argtypes = [
            ctypes.c_void_p, _C_I32_P, _C_I32_P, _C_DBL_P, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P,
        ]
        lib.fm_build_lap3d_phase2.restype = None
        lib.fm_boundary_faces_c10_phase1.argtypes = [_C_I64_P, ctypes.c_int64, _C_VOID_PP]
        lib.fm_boundary_faces_c10_phase1.restype = ctypes.c_int64
        lib.fm_boundary_faces_c10_phase2.argtypes = [
            ctypes.c_void_p, _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_U8_P,
        ]
        lib.fm_boundary_faces_c10_phase2.restype = None
        lib.fm_copy_gmsh_to_ccx.argtypes = [_C_I64_P, _C_I64_P, ctypes.c_int64]
        lib.fm_copy_gmsh_to_ccx.restype = None
        lib.fm_bisect_tet4_phase1.argtypes = [
            _C_I64_P, ctypes.c_int64, ctypes.c_int64, _C_I64_P, _C_I32_P, ctypes.c_int64,
            _C_I64_P, _C_I64_P, _C_I32_P, ctypes.c_int64, _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_bisect_tet4_phase1.restype = None
        lib.fm_bisect_tet4_phase2.argtypes = [
            ctypes.c_void_p, _C_I64_P, _C_I64_P, _C_I32_P, _C_I32_P, _C_I32_P,
        ]
        lib.fm_bisect_tet4_phase2.restype = None
        lib.fm_build_lap2d_phase1.argtypes = [
            _C_DBL_P, _C_I64_P, ctypes.c_int64, _C_I32_P, ctypes.c_int64, _C_I32_P, ctypes.c_int64,
            _C_I32_P, _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_build_lap2d_phase1.restype = None
        lib.fm_build_lap2d_phase2.argtypes = [
            ctypes.c_void_p, _C_I32_P, _C_I32_P, _C_DBL_P, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P,
        ]
        lib.fm_build_lap2d_phase2.restype = None
        lib.fm_repair_corners.argtypes = [
            _C_DBL_P, _C_I64_P, ctypes.c_int64, _C_DBL_P, _C_U8_P,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int,
        ]
        lib.fm_repair_corners.restype = ctypes.c_int
        lib.fm_bincount_conn.argtypes = [_C_I64_P, ctypes.c_int64, ctypes.c_int64, _C_I64_P]
        lib.fm_bincount_conn.restype = None
        lib.fm_region_prim_mask.argtypes = [_C_DBL_P, ctypes.c_int64, ctypes.c_int, _C_DBL_P, _C_U8_P]
        lib.fm_region_prim_mask.restype = None
        lib.fm_bearing_load_weights.argtypes = [
            _C_DBL_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_I64_P,
            _C_I64_P, ctypes.c_int64, _C_DBL_P, ctypes.c_double, _C_I64_P, _C_DBL_P,
        ]
        lib.fm_bearing_load_weights.restype = ctypes.c_int64
        lib.fm_cavity_faces_phase1.argtypes = [
            _C_DBL_P, _C_I64_P, ctypes.c_int64, _C_DBL_P, _C_DBL_P, ctypes.c_double, ctypes.c_int64,
            _C_U8_P, _C_U8_P, _C_I64_P, _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_cavity_faces_phase1.restype = ctypes.c_int
        lib.fm_cavity_faces_phase2.argtypes = [ctypes.c_void_p, _C_I64_P, _C_I64_P]
        lib.fm_cavity_faces_phase2.restype = None
        lib.fm_topo_mark_and_copy.argtypes = [
            _C_I64_P, ctypes.c_int64, _C_U8_P, _C_I64_P, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, _C_U8_P, _C_I64_P,
        ]
        lib.fm_topo_mark_and_copy.restype = None
        lib.fm_eq_reset.argtypes = [ctypes.c_int64]
        lib.fm_eq_reset.restype = None
        lib.fm_eq_step.argtypes = [
            _C_I64_P, _C_I32_P, _C_DBL_P, ctypes.c_int64, ctypes.c_int64,
            _C_U8_P, _C_U8_P, _C_U8_P, _C_I64_P,
            _C_I64_P, _C_I32_P, _C_DBL_P, _C_I64_P, _C_I64_P,
        ]
        lib.fm_eq_step.restype = ctypes.c_int
        lib.fm_conn_weights_cached.argtypes = [
            _C_DBL_P, _C_I64_P, _C_I64_P, ctypes.c_int64, _C_I64_P, _C_I64_P,
            _C_I64_P, ctypes.c_int64, _C_DBL_P, _C_DBL_P,
        ]
        lib.fm_conn_weights_cached.restype = None
        lib.fm_conn_rot_tensor.argtypes = [
            _C_DBL_P, _C_I64_P, _C_DBL_P, ctypes.c_int64, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        lib.fm_conn_rot_tensor.restype = None
        lib.fm_conn_emit_terms.argtypes = [
            _C_I64_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_int64, ctypes.c_int, _C_I64_P, _C_I32_P, _C_DBL_P,
        ]
        lib.fm_conn_emit_terms.restype = ctypes.c_int64
        lib.fm_eq_step_fmt.argtypes = [
            _C_I64_P, _C_I32_P, _C_DBL_P, ctypes.c_int64, ctypes.c_int64,
            _C_U8_P, _C_U8_P, _C_U8_P, _C_I64_P,
            ctypes.c_char_p, ctypes.c_int64, _C_I64_P, _C_I32_P,
        ]
        lib.fm_eq_step_fmt.restype = ctypes.c_int64
        lib.fm_touching_nodes_list.argtypes = [
            _C_I64_P, ctypes.c_int64, ctypes.c_int64, _C_U8_P, _C_I64_P, ctypes.c_int64,
        ]
        lib.fm_touching_nodes_list.restype = ctypes.c_int64
        lib.fm_boundary_faces_c10_mask_phase1.argtypes = [
            _C_I64_P, ctypes.c_int64, _C_U8_P, ctypes.c_int64, _C_VOID_PP,
        ]
        lib.fm_boundary_faces_c10_mask_phase1.restype = ctypes.c_int64
        lib.fm_surf_face_nodes_phase1.argtypes = [
            ctypes.c_int64, _C_I32_P, _C_I32_P, _C_I64_P, _C_I32_P,
            ctypes.c_int64, ctypes.c_int32, _C_I64_P, _C_I64_P, _C_VOID_PP,
        ]
        lib.fm_surf_face_nodes_phase1.restype = ctypes.c_int
        lib.fm_surf_face_nodes_phase2.argtypes = [
            ctypes.c_void_p, _C_I64_P, _C_I64_P, _C_I64_P, _C_I32_P, _C_I64_P, _C_I32_P,
        ]
        lib.fm_surf_face_nodes_phase2.restype = None
        lib.fm_bbox_diag.argtypes = [_C_DBL_P, ctypes.c_int64]
        lib.fm_bbox_diag.restype = ctypes.c_double
        lib.fm_conn_emit_eq_fmt.argtypes = [
            _C_I64_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int64,
            _C_U8_P, _C_U8_P, _C_U8_P, _C_I64_P,
            ctypes.c_char_p, ctypes.c_int64,
            _C_I64_P, _C_I32_P, _C_I64_P,
        ]
        lib.fm_conn_emit_eq_fmt.restype = ctypes.c_int64
        lib.fm_edge_ids.argtypes = [_C_I32_P, _C_I32_P, ctypes.c_int64, _C_I32_P, _C_I32_P, ctypes.c_int64, _C_I32_P]; lib.fm_edge_ids.restype = None
        lib.fm_csr_mul3.argtypes = [ctypes.c_int64, _C_I32_P, _C_I32_P, _C_DBL_P, _C_DBL_P, _C_DBL_P]; lib.fm_csr_mul3.restype = None
        lib.fm_pairs.argtypes = [ctypes.c_int64, _C_DBL_P, _C_I32_P]; lib.fm_pairs.restype = ctypes.c_int

        _LIB = lib
        NATIVE_AVAILABLE = True
        atexit.register(lib.fm_shutdown)
    except (OSError, AttributeError) as e:  # a library without one of the symbols
        _LIB = None
        NATIVE_AVAILABLE = False
        error = f"fm_kernels: {type(e).__name__}: {e}"; LOAD_NOTES.append("native fm_kernels not loaded, numpy path: " + error)
        print(f"[fastmesh.kernels] native kernels NOT loaded, numpy fallbacks in use: {error}", file=sys.stderr, flush=True)


_EQ_FMT_BUF = np.empty(65536, dtype=np.uint8)
_TOUCH_BUF = np.empty(4096, dtype=np.int64)
_load_native()


def tet4_check_qual(X4, conn4, qmin):
    """Parallel straight tet4 check returning (n_bad, qual_float64 (m,)). Native only."""
    X4 = np.ascontiguousarray(X4, dtype=np.float64)
    conn4 = np.ascontiguousarray(conn4, dtype=np.int64)
    q = np.empty(len(conn4), dtype=np.float64)
    bad = int(_LIB.fm_tet4_check_qual(X4.ctypes.data_as(_C_DBL_P), conn4.ctypes.data_as(_C_I64_P), len(conn4), float(qmin),
                                      q.ctypes.data_as(_C_DBL_P)))
    return bad, q


def update_midsides(X, edge_pairs, n4):
    """In-place parallel X[n4 + e] = 0.5 * (X[u] + X[v])."""
    ne = len(edge_pairs)
    if ne == 0:
        return
    if _LIB is not None:
        Xc = np.ascontiguousarray(X, dtype=np.float64)
        ep = np.ascontiguousarray(edge_pairs, dtype=np.int64)
        _LIB.fm_update_midsides(Xc.ctypes.data_as(_C_DBL_P), ep.ctypes.data_as(_C_I64_P), int(n4), int(ne))
        if Xc is not X:  # a strided or non-float64 X was copied: the result goes back into it
            X[n4 : n4 + ne] = Xc[n4 : n4 + ne]
    else:
        X[n4 : n4 + ne] = 0.5 * (X[edge_pairs[:, 0]] + X[edge_pairs[:, 1]])


def project_surf_batch(X, idx_i32, kind, params):
    """In-place parallel analytic surface/curve projection on X[idx_i32].
    kind: 0=Plane, 1=Cylinder, 2=Sphere, 3=Cone, 4=Torus, 5=Circle.
    """
    if _LIB is None or len(idx_i32) == 0:
        return False
    idx = np.ascontiguousarray(idx_i32, dtype=np.int32)
    pr = np.ascontiguousarray(params, dtype=np.float64)
    Xc = np.ascontiguousarray(X, dtype=np.float64)  # X itself when it already is one, else a copy written back below
    if Xc.ndim != 2 or Xc.shape[1] != 3 or idx.min() < 0 or idx.max() >= len(Xc):
        raise ValueError("project_surf_batch: X must be (n, 3) and every index in it")
    _LIB.fm_project_surf_batch(Xc.ctypes.data_as(_C_DBL_P), idx.ctypes.data_as(_C_I32_P), len(idx), int(kind), pr.ctypes.data_as(_C_DBL_P))
    if Xc is not X:
        X[...] = Xc
    return True


def edge_ids(indptr, indices, lo, hi):
    """Where each edge lo-hi stands in the rows of the edge table (csr.edge_rows), -1 for one that is not there; None without the
    native library."""
    if _LIB is None: return None
    ptr, ind = np.ascontiguousarray(indptr, np.int32), np.ascontiguousarray(indices, np.int32)
    lo, hi = np.ascontiguousarray(lo, np.int32), np.ascontiguousarray(hi, np.int32)
    if lo.shape != hi.shape or ptr.ndim != 1 or len(ptr) < 1 or ind.ndim != 1 or len(ind) < ptr[-1]:
        raise ValueError("edge_ids: lo and hi must match and indptr must cover indices")
    out = np.empty(lo.size, dtype=np.int32)
    _LIB.fm_edge_ids(ptr.ctypes.data_as(_C_I32_P), ind.ctypes.data_as(_C_I32_P), len(ptr) - 1, lo.ctypes.data_as(_C_I32_P),
                     hi.ctypes.data_as(_C_I32_P), lo.size, out.ctypes.data_as(_C_I32_P))
    return out


def pairs(C):
    """The column of every row in the cheapest pairing of the square matrix C; None without the native library.
    ValueError when a cost is NaN or infinite (no pairing is the cheapest then)."""
    if _LIB is None: return None
    C = np.ascontiguousarray(C, np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]: raise ValueError(f"pairs: a square matrix, not {C.shape}")
    out = np.arange(len(C), dtype=np.int32)
    if _LIB.fm_pairs(len(C), C.ctypes.data_as(_C_DBL_P), out.ctypes.data_as(_C_I32_P)) != 0:
        raise ValueError("pairs: a cost is NaN or infinite")
    return out


def csr_mul3(A, B):
    """A @ B for a full (n, 3) array; None without the native library."""
    if _LIB is None: return None
    B = np.ascontiguousarray(B, dtype=np.float64)
    ptr, ind = np.ascontiguousarray(A.indptr, np.int32), np.ascontiguousarray(A.indices, np.int32)
    data = np.ascontiguousarray(A.data, np.float64)
    if B.ndim != 2 or B.shape[1] != 3 or len(B) < A.shape[1] or len(ptr) != A.shape[0] + 1 or len(ind) < ptr[-1] or len(data) < ptr[-1]:
        raise ValueError("csr_mul3: the matrix does not fit the (n, 3) array")  # the columns themselves: from_coo keeps them below shape[1]
    out = np.empty((A.shape[0], 3))
    _LIB.fm_csr_mul3(A.shape[0], ptr.ctypes.data_as(_C_I32_P), ind.ctypes.data_as(_C_I32_P), *(a.ctypes.data_as(_C_DBL_P) for a in (data, B, out)))
    return out


def pcg3_csr(L_II, rhs, inv_diag, x_init, tol=1e-4, max_iter=300):
    """Parallel C++ 3-column Jacobi-PCG on the CSR matrix L_II. Returns (X (n,3), iters)."""
    x = np.ascontiguousarray(x_init, dtype=np.float64).copy()
    rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
    id_c = np.ascontiguousarray(inv_diag, dtype=np.float64)
    indptr = np.ascontiguousarray(L_II.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(L_II.indices, dtype=np.int32)
    data = np.ascontiguousarray(L_II.data, dtype=np.float64)
    it = int(_LIB.fm_pcg3_csr(
        L_II.shape[0],
        indptr.ctypes.data_as(_C_I32_P),
        indices.ctypes.data_as(_C_I32_P),
        data.ctypes.data_as(_C_DBL_P),
        id_c.ctypes.data_as(_C_DBL_P),
        rhs_c.ctypes.data_as(_C_DBL_P),
        x.ctypes.data_as(_C_DBL_P),
        float(tol),
        int(max_iter),
    ))
    return x, it


def pcg3_ssor_csr(A_csr, rhs, inv_diag, X0=None, tol=1e-4, max_iter=200, omega=1.3):
    """SSOR-preconditioned 3-column CG on sorted-column SPD CSR matrix."""
    n = A_csr.shape[0]
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    inv_diag = np.ascontiguousarray(inv_diag, dtype=np.float64)
    indptr = np.ascontiguousarray(A_csr.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(A_csr.indices, dtype=np.int32)
    data = np.ascontiguousarray(A_csr.data, dtype=np.float64)
    X = np.zeros((n, 3), dtype=np.float64) if X0 is None else np.ascontiguousarray(X0, dtype=np.float64).copy()
    iters = int(_LIB.fm_pcg3_ssor_csr(
        n,
        indptr.ctypes.data_as(_C_I32_P),
        indices.ctypes.data_as(_C_I32_P),
        data.ctypes.data_as(_C_DBL_P),
        inv_diag.ctypes.data_as(_C_DBL_P),
        rhs.ctypes.data_as(_C_DBL_P),
        X.ctypes.data_as(_C_DBL_P),
        float(tol),
        int(max_iter),
        float(omega),
    ))
    return X, iters


def build_lap3d_csr(X0, edge_pairs, conn10, n4, free_id, bc_id, n_free, n_bc):
    """Build (L_II_csr, L_IB_csr, inv_diag) in C++ from unique edge_pairs (ne, 2)."""
    from . import csr
    X0_c = np.ascontiguousarray(X0, dtype=np.float64)
    ep_c = np.ascontiguousarray(edge_pairs, dtype=np.int64)
    c10_c = np.ascontiguousarray(conn10, dtype=np.int64) if conn10 is not None else None
    fid_c = np.ascontiguousarray(free_id, dtype=np.int32)
    bid_c = np.ascontiguousarray(bc_id, dtype=np.int32)
    nnz_II = ctypes.c_int64(0)
    nnz_IB = ctypes.c_int64(0)
    state = State(_LIB)
    c10_p = c10_c.ctypes.data_as(_C_I64_P) if c10_c is not None else ctypes.cast(0, _C_I64_P)
    m = len(c10_c) if c10_c is not None else 0
    ok = int(_LIB.fm_build_lap3d_phase1(
        X0_c.ctypes.data_as(_C_DBL_P), ep_c.ctypes.data_as(_C_I64_P), len(ep_c),
        c10_p, m, int(n4),
        fid_c.ctypes.data_as(_C_I32_P), bid_c.ctypes.data_as(_C_I32_P),
        int(n_free), int(n_bc),
        ctypes.byref(nnz_II), ctypes.byref(nnz_IB), ctypes.byref(state),
    ))
    if not ok:
        return None, None, None
    indptr_II = np.empty(n_free + 1, dtype=np.int32)
    indices_II = np.empty(nnz_II.value, dtype=np.int32)
    data_II = np.empty(nnz_II.value, dtype=np.float64)
    indptr_IB = np.empty(n_free + 1, dtype=np.int32)
    indices_IB = np.empty(nnz_IB.value, dtype=np.int32)
    data_IB = np.empty(nnz_IB.value, dtype=np.float64)
    inv_diag = np.empty(n_free, dtype=np.float64)
    _LIB.fm_build_lap3d_phase2(
        state.take(),
        indptr_II.ctypes.data_as(_C_I32_P), indices_II.ctypes.data_as(_C_I32_P), data_II.ctypes.data_as(_C_DBL_P),
        indptr_IB.ctypes.data_as(_C_I32_P), indices_IB.ctypes.data_as(_C_I32_P), data_IB.ctypes.data_as(_C_DBL_P),
        inv_diag.ctypes.data_as(_C_DBL_P),
    )
    L_II = csr.Csr(indptr_II, indices_II, data_II, (n_free, n_free))
    L_IB = csr.Csr(indptr_IB, indices_IB, data_IB, (n_free, n_bc))
    return L_II, L_IB, inv_diag


def boundary_faces_c10(conn_gmsh, n_mesh, n_surf=0, surf_mask=None):
    """Stride-10 direct boundary face extraction returning (bf_el, bf_k, bf_c3, bf_m3, bnd_mask_bool)."""
    c10 = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    m = len(c10)
    if m == 0:
        return (
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.int64), np.empty((0, 3), dtype=np.int64),
            np.zeros(n_mesh, dtype=bool),
        )
    if _LIB is None:
        bf_el, bf_k, bf_c3 = boundary_faces(c10[:, :4], n_mesh)
        bf_m3 = c10[bf_el[:, None], FMID_GMSH[bf_k]]
        bmask = np.zeros(n_mesh, dtype=bool)
        bmask[bf_c3] = True
        bmask[bf_m3] = True
        return bf_el, bf_k, bf_c3, bf_m3, bmask
    state = State(_LIB)
    if surf_mask is None and n_surf:
        surf_mask = np.ones(n_surf, dtype=np.uint8)
    if surf_mask is not None:
        sm = np.ascontiguousarray(surf_mask, dtype=np.uint8)
        n_bf = int(_LIB.fm_boundary_faces_c10_mask_phase1(
            c10.ctypes.data_as(_C_I64_P), m, sm.ctypes.data_as(_C_U8_P), len(sm), ctypes.byref(state)
        ))
    else:
        n_bf = int(_LIB.fm_boundary_faces_c10_phase1(c10.ctypes.data_as(_C_I64_P), m, ctypes.byref(state)))
    bf_el = np.empty(n_bf, dtype=np.int64)
    bf_k = np.empty(n_bf, dtype=np.int64)
    bf_c3 = np.empty((n_bf, 3), dtype=np.int64)
    bf_m3 = np.empty((n_bf, 3), dtype=np.int64)
    bmask_u8 = np.zeros(n_mesh, dtype=np.uint8)
    _LIB.fm_boundary_faces_c10_phase2(
        state.take(), c10.ctypes.data_as(_C_I64_P),
        bf_el.ctypes.data_as(_C_I64_P), bf_k.ctypes.data_as(_C_I64_P),
        bf_c3.ctypes.data_as(_C_I64_P), bf_m3.ctypes.data_as(_C_I64_P),
        bmask_u8.ctypes.data_as(_C_U8_P),
    )
    return bf_el, bf_k, bf_c3, bf_m3, bmask_u8.view(np.bool_)


def surf_face_nodes(n4: int, indptr, indices, tris, tri_fids, max_fid: int):
    """Parallel C++ per-CAD-face node/edge extraction + sorted fid_keys/fid_vals. Native only."""
    if _LIB is None:
        return None
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    ix = np.ascontiguousarray(indices, dtype=np.int32)
    tr = np.ascontiguousarray(tris, dtype=np.int64)
    tf = np.ascontiguousarray(tri_fids, dtype=np.int32)
    n_tris = len(tr)
    if n_tris == 0 or max_fid <= 0:
        return None
    tot_fn = ctypes.c_int64(0)
    tot_e = ctypes.c_int64(0)
    state = State(_LIB)
    ok = _LIB.fm_surf_face_nodes_phase1(
        int(n4), ip.ctypes.data_as(_C_I32_P), ix.ctypes.data_as(_C_I32_P),
        tr.ctypes.data_as(_C_I64_P), tf.ctypes.data_as(_C_I32_P),
        n_tris, int(max_fid), ctypes.byref(tot_fn), ctypes.byref(tot_e), ctypes.byref(state),
    )
    if not ok:
        return None
    fn_ptr = np.empty(max_fid + 2, dtype=np.int64)
    fn_nodes = np.empty(tot_fn.value, dtype=np.int64)
    e_ptr = np.empty(max_fid + 2, dtype=np.int64)
    e_out = np.empty(tot_e.value, dtype=np.int32)
    fid_keys = np.empty(n_tris, dtype=np.int64)
    fid_vals = np.empty(n_tris, dtype=np.int32)
    _LIB.fm_surf_face_nodes_phase2(
        state.take(),
        fn_ptr.ctypes.data_as(_C_I64_P), fn_nodes.ctypes.data_as(_C_I64_P),
        e_ptr.ctypes.data_as(_C_I64_P), e_out.ctypes.data_as(_C_I32_P),
        fid_keys.ctypes.data_as(_C_I64_P), fid_vals.ctypes.data_as(_C_I32_P),
    )
    fn = {}
    e_by_fid = {}
    for f in range(1, max_fid + 1):
        p0 = int(fn_ptr[f]); p1 = int(fn_ptr[f + 1])
        if p1 > p0:
            fn[f] = fn_nodes[p0:p1]
            e_by_fid[f] = e_out[int(e_ptr[f]):int(e_ptr[f + 1])]
    return fn, e_by_fid, fid_keys, fid_vals


def copy_gmsh_to_ccx(conn_gmsh):
    """Parallel copy of (m, 10) gmsh connectivity to CalculiX C3D10 order (swapping cols 8 and 9)."""
    c = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    m = len(c)
    out = np.empty((m, 10), dtype=np.int64)
    if m == 0:
        return out
    if _LIB is not None:
        _LIB.fm_copy_gmsh_to_ccx(c.ctypes.data_as(_C_I64_P), out.ctypes.data_as(_C_I64_P), m)
    else:
        out[:] = c
        out[:, 8] = c[:, 9]
        out[:, 9] = c[:, 8]
    return out


def bisect_tet4(c4, n4, tri_c3, tri_fid, mark_u, mark_v, mark_rank):
    """Conformal priority-edge tet4 + boundary-triangle bisection (native only).
    Returns (c4_out (m2,4), tri_out (nt2,3), tri_fid_out (nt2,), new_v_f1 (nm,), new_v_f2 (nm,)).
    """
    c4_c = np.ascontiguousarray(c4, dtype=np.int64)
    tri_c = np.ascontiguousarray(tri_c3, dtype=np.int64)
    tfid_c = np.ascontiguousarray(tri_fid, dtype=np.int32)
    mu_c = np.ascontiguousarray(mark_u, dtype=np.int64)
    mv_c = np.ascontiguousarray(mark_v, dtype=np.int64)
    mr_c = np.ascontiguousarray(mark_rank, dtype=np.int32)
    out_m = ctypes.c_int64(0)
    out_nt = ctypes.c_int64(0)
    state = State(_LIB)
    _LIB.fm_bisect_tet4_phase1(
        c4_c.ctypes.data_as(_C_I64_P), len(c4_c), int(n4),
        tri_c.ctypes.data_as(_C_I64_P), tfid_c.ctypes.data_as(_C_I32_P), len(tri_c),
        mu_c.ctypes.data_as(_C_I64_P), mv_c.ctypes.data_as(_C_I64_P), mr_c.ctypes.data_as(_C_I32_P), len(mu_c),
        ctypes.byref(out_m), ctypes.byref(out_nt), ctypes.byref(state),
    )
    c4_out = np.empty((out_m.value, 4), dtype=np.int64)
    tri_out = np.empty((out_nt.value, 3), dtype=np.int64)
    tri_fid_out = np.empty(out_nt.value, dtype=np.int32)
    new_v_f1 = np.empty(len(mu_c), dtype=np.int32)
    new_v_f2 = np.empty(len(mu_c), dtype=np.int32)
    _LIB.fm_bisect_tet4_phase2(
        state.take(),
        c4_out.ctypes.data_as(_C_I64_P),
        tri_out.ctypes.data_as(_C_I64_P),
        tri_fid_out.ctypes.data_as(_C_I32_P),
        new_v_f1.ctypes.data_as(_C_I32_P),
        new_v_f2.ctypes.data_as(_C_I32_P),
    )
    return c4_out, tri_out, tri_fid_out, new_v_f1, new_v_f2


def build_lap2d_csr(X0, tris, int_nodes, bnd_nodes, work_id):
    """Fast C++ 2D face Laplacian CSR builder -> (L_ff_csr, L_fb_csr, inv_diag). Native only."""
    from . import csr
    X0 = np.ascontiguousarray(X0, dtype=np.float64)
    tris = np.ascontiguousarray(tris, dtype=np.int64)
    int_nodes = np.ascontiguousarray(int_nodes, dtype=np.int32)
    bnd_nodes = np.ascontiguousarray(bnd_nodes, dtype=np.int32)
    work_id = _io(work_id, "build_lap2d_csr", np.int32)
    n_int = len(int_nodes)
    n_bnd = len(bnd_nodes)
    nnz_ff = ctypes.c_int64(0)
    nnz_fb = ctypes.c_int64(0)
    state = State(_LIB)
    _LIB.fm_build_lap2d_phase1(
        X0.ctypes.data_as(_C_DBL_P),
        tris.ctypes.data_as(_C_I64_P),
        len(tris),
        int_nodes.ctypes.data_as(_C_I32_P),
        n_int,
        bnd_nodes.ctypes.data_as(_C_I32_P),
        n_bnd,
        work_id.ctypes.data_as(_C_I32_P),
        ctypes.byref(nnz_ff),
        ctypes.byref(nnz_fb),
        ctypes.byref(state),
    )
    indptr_ff = np.empty(n_int + 1, dtype=np.int32)
    indices_ff = np.empty(nnz_ff.value, dtype=np.int32)
    data_ff = np.empty(nnz_ff.value, dtype=np.float64)
    indptr_fb = np.empty(n_int + 1, dtype=np.int32)
    indices_fb = np.empty(nnz_fb.value, dtype=np.int32)
    data_fb = np.empty(nnz_fb.value, dtype=np.float64)
    inv_diag = np.empty(n_int, dtype=np.float64)
    _LIB.fm_build_lap2d_phase2(
        state.take(),
        indptr_ff.ctypes.data_as(_C_I32_P),
        indices_ff.ctypes.data_as(_C_I32_P),
        data_ff.ctypes.data_as(_C_DBL_P),
        indptr_fb.ctypes.data_as(_C_I32_P),
        indices_fb.ctypes.data_as(_C_I32_P),
        data_fb.ctypes.data_as(_C_DBL_P),
        inv_diag.ctypes.data_as(_C_DBL_P),
    )
    L_ff = csr.Csr(indptr_ff, indices_ff, data_ff, (n_int, n_int))
    L_fb = csr.Csr(indptr_fb, indices_fb, data_fb, (n_int, n_bnd))
    return L_ff, L_fb, inv_diag


def repair_corners(X, conn, qual, free_mask, n4, lim, max_sweeps=6):
    """In-place C++ interior corner quality repair. Returns bool (changed). Native only.
    X and qual are written in place, also when they had to be copied to contiguous float64 for the call."""
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    conn = np.ascontiguousarray(conn, dtype=np.int64)
    qc = np.ascontiguousarray(qual, dtype=np.float64)
    free_u8 = np.ascontiguousarray(free_mask, dtype=np.uint8)
    stride = int(conn.shape[1])
    changed = bool(_LIB.fm_repair_corners(
        Xc.ctypes.data_as(_C_DBL_P),
        conn.ctypes.data_as(_C_I64_P),
        stride,
        qc.ctypes.data_as(_C_DBL_P),
        free_u8.ctypes.data_as(_C_U8_P),
        int(n4),
        len(conn),
        float(lim),
        int(max_sweeps),
    ))
    if Xc is not X:
        X[...] = Xc
    if qc is not qual and isinstance(qual, np.ndarray):
        qual[...] = qc
    return changed


def select_marked_mid(conn10, mark_u8):
    """Indices of tet10 elements with a marked mid-side node. Native only."""
    conn10, mark_u8 = np.ascontiguousarray(conn10, np.int64), np.ascontiguousarray(mark_u8, np.uint8)
    out = np.empty(len(conn10), dtype=np.int64)
    k = int(_LIB.fm_select_marked_mid(conn10.ctypes.data_as(_C_I64_P), len(conn10), mark_u8.ctypes.data_as(_C_U8_P),
                                      out.ctypes.data_as(_C_I64_P)))
    return out[:k]


def bincount_conn(conn_gmsh, n_nodes):
    """Parallel element-incidence count per node across (m, 10) connectivity."""
    c = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    if _LIB is None:
        return np.bincount(c.ravel(), minlength=n_nodes)
    out = np.empty(n_nodes, dtype=np.int64)
    _LIB.fm_bincount_conn(c.ctypes.data_as(_C_I64_P), len(c), int(n_nodes), out.ctypes.data_as(_C_I64_P))
    return out


def region_prim_mask(X, kind_id, params):
    """Parallel C++ geometric primitive mask over X (n, 3). Native only."""
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    pr = np.ascontiguousarray(params, dtype=np.float64)
    out_u8 = np.empty(len(X_c), dtype=np.uint8)
    _LIB.fm_region_prim_mask(X_c.ctypes.data_as(_C_DBL_P), len(X_c), int(kind_id), pr.ctypes.data_as(_C_DBL_P), out_u8.ctypes.data_as(_C_U8_P))
    return out_u8.view(np.bool_)


def bearing_load_weights(X, conn_gmsh, bf_el, bf_k, bf_c3, bf_m3, sel, Fh, F_norm):
    """C++ bearing load face filtering & midside nodal weight assembly -> (nz_1b, w_nz). Native only."""
    sel_c = np.ascontiguousarray(sel, dtype=np.int64)
    fh_c = np.ascontiguousarray(Fh, dtype=np.float64)
    X, conn_gmsh = np.ascontiguousarray(X, np.float64), np.ascontiguousarray(conn_gmsh, np.int64)
    bf_el, bf_k, bf_c3, bf_m3 = (np.ascontiguousarray(a, np.int64) for a in (bf_el, bf_k, bf_c3, bf_m3))
    max_n = max(1, len(sel_c) * 3)
    out_n = np.empty(max_n, dtype=np.int64)
    out_w = np.empty(max_n, dtype=np.float64)
    k = int(_LIB.fm_bearing_load_weights(
        X.ctypes.data_as(_C_DBL_P), conn_gmsh.ctypes.data_as(_C_I64_P),
        bf_el.ctypes.data_as(_C_I64_P), bf_k.ctypes.data_as(_C_I64_P),
        bf_c3.ctypes.data_as(_C_I64_P), bf_m3.ctypes.data_as(_C_I64_P),
        sel_c.ctypes.data_as(_C_I64_P), len(sel_c),
        fh_c.ctypes.data_as(_C_DBL_P), float(F_norm),
        out_n.ctypes.data_as(_C_I64_P), out_w.ctypes.data_as(_C_DBL_P),
    ))
    return out_n[:k], out_w[:k]


def cavity_faces_bbox(Xp, conn4, lo, hi, max_share):
    """C++ bbox drop + 4-iter closure + cavity boundary extraction -> (status, n_drop, drop_bool, adj_bool, S_int, S_ext)."""
    X_c = np.ascontiguousarray(Xp, dtype=np.float64)
    c4 = np.ascontiguousarray(conn4, dtype=np.int64)
    lo_c = np.ascontiguousarray(lo, dtype=np.float64)
    hi_c = np.ascontiguousarray(hi, dtype=np.float64)
    drop_u8 = np.empty(len(c4), dtype=np.uint8)
    adj_u8 = np.empty(len(c4), dtype=np.uint8)
    n_drop = ctypes.c_int64(0)
    n_int = ctypes.c_int64(0)
    n_ext = ctypes.c_int64(0)
    state = State(_LIB)
    rc = int(_LIB.fm_cavity_faces_phase1(
        X_c.ctypes.data_as(_C_DBL_P), c4.ctypes.data_as(_C_I64_P), len(c4),
        lo_c.ctypes.data_as(_C_DBL_P), hi_c.ctypes.data_as(_C_DBL_P), float(max_share), len(X_c),
        drop_u8.ctypes.data_as(_C_U8_P), adj_u8.ctypes.data_as(_C_U8_P),
        ctypes.byref(n_drop), ctypes.byref(n_int), ctypes.byref(n_ext), ctypes.byref(state),
    ))
    if rc <= 0:
        return rc, int(n_drop.value), drop_u8.view(np.bool_), adj_u8.view(np.bool_), np.empty((0, 3), dtype=np.int64), np.empty((0, 3), dtype=np.int64)
    s_int = np.empty((n_int.value, 3), dtype=np.int64)
    s_ext = np.empty((n_ext.value, 3), dtype=np.int64)
    _LIB.fm_cavity_faces_phase2(state.take(), s_int.ctypes.data_as(_C_I64_P), s_ext.ctypes.data_as(_C_I64_P))
    return rc, int(n_drop.value), drop_u8.view(np.bool_), adj_u8.view(np.bool_), s_int, s_ext


def topo_mark_and_copy(c10, drop_bool, cn, nP, n_xa, out_kept_conn=None):
    """C++ parallel usedm mark + kept-element copy for topo_fast stitch. Native only."""
    c10_c = np.ascontiguousarray(c10, dtype=np.int64)
    drop_u8 = np.ascontiguousarray(drop_bool, dtype=np.uint8)
    cn_c = np.ascontiguousarray(cn, dtype=np.int64)
    usedm = np.empty(n_xa, dtype=np.uint8)
    out_p = _io(out_kept_conn, "topo_mark_and_copy", np.int64).ctypes.data_as(_C_I64_P) if out_kept_conn is not None else ctypes.cast(0, _C_I64_P)
    _LIB.fm_topo_mark_and_copy(
        c10_c.ctypes.data_as(_C_I64_P), len(c10_c), drop_u8.ctypes.data_as(_C_U8_P),
        cn_c.ctypes.data_as(_C_I64_P), len(cn_c), int(nP), int(n_xa),
        usedm.ctypes.data_as(_C_U8_P), out_p,
    )
    return usedm.view(np.bool_)


_EQ_RANGE = "equation term out of range: node outside 1..n_mesh or dof outside 1..3"


def eq_reset(n_mesh):
    _LIB.fm_eq_reset(int(n_mesh))


def eq_step(nodes_1b, dofs_1b, coefs, n_mesh, blocked_u8, dep_u8, near_u8, ecnt):
    """C++ equation reduction & pivot pick -> (ok, out_n, out_d, out_c, pick_idx). Native only.
    Terms of the same node and dof come back as one, their sum. ValueError when a node is outside 1..n_mesh or a dof outside 1..3."""
    n_c = np.ascontiguousarray(nodes_1b, dtype=np.int64)
    d_c = np.ascontiguousarray(dofs_1b, dtype=np.int32)
    f_c = np.ascontiguousarray(coefs, dtype=np.float64)
    k = len(n_c)
    out_n = np.empty(k, dtype=np.int64)
    out_d = np.empty(k, dtype=np.int32)
    out_c = np.empty(k, dtype=np.float64)
    out_k = ctypes.c_int64(0)
    pick = ctypes.c_int64(0)
    blocked_u8, near_u8 = np.ascontiguousarray(blocked_u8, np.uint8), np.ascontiguousarray(near_u8, np.uint8)
    dep_u8 = _io(dep_u8, "eq_step", np.uint8, np.bool_)
    ec_p = np.ascontiguousarray(ecnt, np.int64).ctypes.data_as(_C_I64_P) if ecnt is not None else ctypes.cast(0, _C_I64_P)
    ok = int(_LIB.fm_eq_step(
        n_c.ctypes.data_as(_C_I64_P), d_c.ctypes.data_as(_C_I32_P), f_c.ctypes.data_as(_C_DBL_P),
        k, int(n_mesh),
        blocked_u8.ctypes.data_as(_C_U8_P), dep_u8.ctypes.data_as(_C_U8_P), near_u8.ctypes.data_as(_C_U8_P),
        ec_p,
        out_n.ctypes.data_as(_C_I64_P), out_d.ctypes.data_as(_C_I32_P), out_c.ctypes.data_as(_C_DBL_P),
        ctypes.byref(out_k), ctypes.byref(pick),
    ))
    if ok < 0:
        raise ValueError(_EQ_RANGE)
    k2 = out_k.value
    return bool(ok), out_n[:k2], out_d[:k2], out_c[:k2], int(pick.value)


def conn_weights_cached(X, bc3, s, cnt_s, inv, ids):
    """C++ cached coupling weight + centroid computation -> (wt (K,), c (3,)). Native only."""
    X = np.ascontiguousarray(X, np.float64)
    bc3, s, cnt_s, inv, ids = (np.ascontiguousarray(a, np.int64) for a in (bc3, s, cnt_s, inv, ids))
    n_ids = len(ids)
    wt = np.empty(n_ids, dtype=np.float64)
    c = np.empty(3, dtype=np.float64)
    _LIB.fm_conn_weights_cached(
        X.ctypes.data_as(_C_DBL_P), bc3.ctypes.data_as(_C_I64_P),
        s.ctypes.data_as(_C_I64_P), len(s),
        cnt_s.ctypes.data_as(_C_I64_P), inv.ctypes.data_as(_C_I64_P),
        ids.ctypes.data_as(_C_I64_P), n_ids,
        wt.ctypes.data_as(_C_DBL_P), c.ctypes.data_as(_C_DBL_P),
    )
    return wt, c


def conn_rot_tensor(X, ids, wt):
    """C++ distributing coupling centroid, C (K,3,3), and thr (K,). Native only."""
    X, ids, wt = np.ascontiguousarray(X, np.float64), np.ascontiguousarray(ids, np.int64), np.ascontiguousarray(wt, np.float64)
    K = len(ids)
    c = np.empty(3, dtype=np.float64)
    C = np.empty((K, 3, 3), dtype=np.float64)
    thr = np.empty(K, dtype=np.float64)
    _LIB.fm_conn_rot_tensor(
        X.ctypes.data_as(_C_DBL_P), ids.ctypes.data_as(_C_I64_P), wt.ctypes.data_as(_C_DBL_P),
        K, c.ctypes.data_as(_C_DBL_P), C.ctypes.data_as(_C_DBL_P), thr.ctypes.data_as(_C_DBL_P),
    )
    return c, C, thr


def conn_emit_terms(ids, wt, at, c, C, thr, dof):
    """C++ distributing coupling term emitter -> (nodes_1b, dofs_1b, coefs). Native only."""
    ids = np.ascontiguousarray(ids, np.int64)
    wt, c, C, thr = (np.ascontiguousarray(a, np.float64) for a in (wt, c, C, thr))
    K = len(ids)
    at_c = np.ascontiguousarray(at, dtype=np.float64)
    out_n = np.empty(3 * K, dtype=np.int64)
    out_d = np.empty(3 * K, dtype=np.int32)
    out_cf = np.empty(3 * K, dtype=np.float64)
    m = int(_LIB.fm_conn_emit_terms(
        ids.ctypes.data_as(_C_I64_P), wt.ctypes.data_as(_C_DBL_P),
        at_c.ctypes.data_as(_C_DBL_P), c.ctypes.data_as(_C_DBL_P),
        C.ctypes.data_as(_C_DBL_P), thr.ctypes.data_as(_C_DBL_P),
        K, int(dof),
        out_n.ctypes.data_as(_C_I64_P), out_d.ctypes.data_as(_C_I32_P), out_cf.ctypes.data_as(_C_DBL_P),
    ))
    return out_n[:m], out_d[:m], out_cf[:m]


def eq_step_fmt(nodes_1b, dofs_1b, coefs, n_mesh, blocked_u8, dep_u8, near_u8, ecnt):
    """Fused C++ eq_step + ASCII *EQUATION formatting -> (ok, text, pick_node_0b, pick_dof_0b). Native only."""
    global _EQ_FMT_BUF
    n_c = np.ascontiguousarray(nodes_1b, dtype=np.int64)
    d_c = np.ascontiguousarray(dofs_1b, dtype=np.int32)
    c_c = np.ascontiguousarray(coefs, dtype=np.float64)
    k = len(n_c)
    cap = max(128, k * 44 + 64)
    if len(_EQ_FMT_BUF) < cap:
        _EQ_FMT_BUF = np.empty(max(cap, len(_EQ_FMT_BUF) * 2), dtype=np.uint8)
    blocked_u8, near_u8 = np.ascontiguousarray(blocked_u8, np.uint8), np.ascontiguousarray(near_u8, np.uint8)
    dep_u8 = _io(dep_u8, "eq_step", np.uint8, np.bool_)
    ec_p = np.ascontiguousarray(ecnt, np.int64).ctypes.data_as(_C_I64_P) if ecnt is not None else ctypes.cast(0, _C_I64_P)
    p_nd = ctypes.c_int64(-1)
    p_df = ctypes.c_int32(-1)
    written = int(_LIB.fm_eq_step_fmt(
        n_c.ctypes.data_as(_C_I64_P), d_c.ctypes.data_as(_C_I32_P), c_c.ctypes.data_as(_C_DBL_P),
        k, int(n_mesh),
        blocked_u8.ctypes.data_as(_C_U8_P), dep_u8.ctypes.data_as(_C_U8_P), near_u8.ctypes.data_as(_C_U8_P),
        ec_p,
        _EQ_FMT_BUF.ctypes.data_as(ctypes.c_char_p), len(_EQ_FMT_BUF),
        ctypes.byref(p_nd), ctypes.byref(p_df),
    ))
    if written == -3:
        raise ValueError(_EQ_RANGE)
    if written <= 0:
        return False, "", -1, -1
    return True, ctypes.string_at(_EQ_FMT_BUF.ctypes.data, written).decode("ascii"), int(p_nd.value), int(p_df.value)


def bbox_diag(X) -> float:
    """Single-pass SIMD bounding-box diagonal of X (n, 3). Native fast path."""
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    if len(Xc) == 0:
        return 0.0
    if _LIB is not None:
        return float(_LIB.fm_bbox_diag(Xc.ctypes.data_as(_C_DBL_P), len(Xc)))
    return float(np.linalg.norm(Xc.max(axis=0) - Xc.min(axis=0)))


def conn_emit_eq_fmt(ids, wt, at, c, C, thr, dof, n_mesh, blocked_u8, dep_u8, near_u8, ecnt):
    """Fused C++ emit_terms + eq_step + ASCII *EQUATION formatting -> (ok, text, pick_n0b, pick_d0b, k_terms). Native only."""
    global _EQ_FMT_BUF
    ids = np.ascontiguousarray(ids, np.int64)
    wt, c, C, thr = (np.ascontiguousarray(a, np.float64) for a in (wt, c, C, thr))
    K = len(ids)
    cap = max(128, 3 * K * 44 + 64)
    if len(_EQ_FMT_BUF) < cap:
        _EQ_FMT_BUF = np.empty(max(cap, len(_EQ_FMT_BUF) * 2), dtype=np.uint8)
    at_c = np.ascontiguousarray(at, dtype=np.float64)
    blocked_u8, near_u8 = np.ascontiguousarray(blocked_u8, np.uint8), np.ascontiguousarray(near_u8, np.uint8)
    dep_u8 = _io(dep_u8, "eq_step", np.uint8, np.bool_)
    ec_p = np.ascontiguousarray(ecnt, np.int64).ctypes.data_as(_C_I64_P) if ecnt is not None else ctypes.cast(0, _C_I64_P)
    p_nd = ctypes.c_int64(-1)
    p_df = ctypes.c_int32(-1)
    k_out = ctypes.c_int64(0)
    written = int(_LIB.fm_conn_emit_eq_fmt(
        ids.ctypes.data_as(_C_I64_P), wt.ctypes.data_as(_C_DBL_P),
        at_c.ctypes.data_as(_C_DBL_P), c.ctypes.data_as(_C_DBL_P),
        C.ctypes.data_as(_C_DBL_P), thr.ctypes.data_as(_C_DBL_P),
        K, int(dof), int(n_mesh),
        blocked_u8.ctypes.data_as(_C_U8_P), dep_u8.ctypes.data_as(_C_U8_P), near_u8.ctypes.data_as(_C_U8_P),
        ec_p,
        _EQ_FMT_BUF.ctypes.data_as(ctypes.c_char_p), len(_EQ_FMT_BUF),
        ctypes.byref(p_nd), ctypes.byref(p_df), ctypes.byref(k_out),
    ))
    if written == -3:
        raise ValueError(_EQ_RANGE)
    if written <= 0:
        return False, "", -1, -1, int(k_out.value)
    return True, ctypes.string_at(_EQ_FMT_BUF.ctypes.data, written).decode("ascii"), int(p_nd.value), int(p_df.value), int(k_out.value)


def touching_nodes_list(conn_gmsh, target_node: int, near_mask):
    """Mark near_mask for elements touching target_node and return compact int64 ndarray of touching nodes (or None if >4096)."""
    conn_c = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    mask_u8 = _io(near_mask, "touching nodes", np.bool_, np.uint8).view(np.uint8)
    cnt = int(_LIB.fm_touching_nodes_list(
        conn_c.ctypes.data_as(_C_I64_P), len(conn_c), int(target_node),
        mask_u8.ctypes.data_as(_C_U8_P), _TOUCH_BUF.ctypes.data_as(_C_I64_P), len(_TOUCH_BUF),
    ))
    if cnt < 0:
        return None
    return _TOUCH_BUF[:cnt].copy()


def get_threads() -> int:
    return int(_LIB.fm_get_threads()) if _LIB is not None else 1


# ---------------------------------------------------------------------------
# Pure-NumPy fallbacks (exact mathematical match to app/engine.py)
# ---------------------------------------------------------------------------
def _det3_np(J):
    return (
        J[..., 0, 0] * (J[..., 1, 1] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 1])
        - J[..., 0, 1] * (J[..., 1, 0] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 0])
        + J[..., 0, 2] * (J[..., 1, 0] * J[..., 2, 1] - J[..., 1, 1] * J[..., 2, 0])
    )


def _inverted_and_quality_np(X, conn_gmsh, want_quality=True):
    m = len(conn_gmsh)
    p0 = X[conn_gmsh[:, 0]]
    p1 = X[conn_gmsh[:, 1]]
    p2 = X[conn_gmsh[:, 2]]
    p3 = X[conn_gmsh[:, 3]]
    e01 = p1 - p0
    e02 = p2 - p0
    e03 = p3 - p0
    e12 = p2 - p1
    e13 = p3 - p1
    e23 = p3 - p2
    vol6 = np.einsum("ij,ij->i", np.cross(e01, e02), e03)
    l01 = (e01 * e01).sum(1)
    l02 = (e02 * e02).sum(1)
    l03 = (e03 * e03).sum(1)
    l12 = (e12 * e12).sum(1)
    l13 = (e13 * e13).sum(1)
    l23 = (e23 * e23).sum(1)
    l2 = np.maximum.reduce([l01, l02, l03, l12, l13, l23])
    if want_quality:
        sl6 = l01 + l02 + l03 + l12 + l13 + l23
        den = np.sqrt(sl6 / 6.0) ** 3
        q = np.divide(6.0 * np.sqrt(2.0) * (vol6 / 6.0), den, out=np.zeros(m, dtype=np.float64), where=den > 0)
    else:
        q = None
    bad = ~(vol6 > 1e-6 * l2 * np.sqrt(l2))
    curved = np.zeros(m, dtype=bool)
    edges_l2 = ((0, 1, 4, l01), (1, 2, 5, l12), (0, 2, 6, l02), (0, 3, 7, l03), (2, 3, 8, l23), (1, 3, 9, l13))
    ps = (p0, p1, p2, p3)
    for i, j, k, lij in edges_l2:
        diff = X[conn_gmsh[:, k]] - 0.5 * (ps[i] + ps[j])
        curved |= (diff * diff).sum(1) > 1e-18 * lij
    ci = np.flatnonzero(curved & ~bad)
    if len(ci):
        Pc = np.ascontiguousarray(X[conn_gmsh[ci]].transpose(0, 2, 1))
        J = (Pc @ _DN_FLAT).reshape(len(ci), 3, _N_JPTS, 3).transpose(0, 2, 1, 3)
        bad[ci] = ~(_det3_np(J) > 0.0).all(axis=1)
    return bad, q


def _tet4_to_tet10_np(X4, conn4):
    n4 = len(X4)
    m = len(conn4)
    a = conn4[:, [0, 1, 0, 0, 2, 1]]
    b = conn4[:, [1, 2, 2, 3, 3, 3]]
    u = np.minimum(a, b)
    v = np.maximum(a, b)
    keys_all = ((u << 28) | v).ravel()
    edge_keys, inv = np.unique(keys_all, return_inverse=True)
    eu = edge_keys >> 28
    ev = edge_keys & ((1 << 28) - 1)
    edge_pairs = np.column_stack([eu, ev]).astype(np.int64)
    mid_xyz = 0.5 * (X4[eu] + X4[ev])
    X10 = np.vstack([X4, mid_xyz])
    conn10 = np.empty((m, 10), dtype=np.int64)
    conn10[:, :4] = conn4
    conn10[:, 4:] = n4 + inv.reshape(m, 6)
    return X10, conn10, edge_keys, edge_pairs


def _boundary_faces_np(conn4, n_corners):
    m = len(conn4)
    Fo = np.concatenate([conn4[:, list(f)] for f in FACES], axis=0)
    Fs = np.sort(Fo, axis=1)
    if n_corners < (1 << 21):
        packed = (Fs[:, 0] << 42) | (Fs[:, 1] << 21) | Fs[:, 2]
        _, ix, cnt = np.unique(packed, return_index=True, return_counts=True)
    else:
        _, ix, cnt = np.unique(Fs, axis=0, return_index=True, return_counts=True)
    bf_ix = ix[cnt == 1]
    bf_el = bf_ix % m
    bf_k = bf_ix // m
    bf_c3 = np.ascontiguousarray(Fo[bf_ix], dtype=np.int64)
    return bf_el, bf_k, bf_c3


def _check_seams_np(X, node_idx, tol):
    P = X if node_idx is None else X[node_idx]
    q = np.ascontiguousarray(np.round(P / tol).astype(np.int64))
    _, first = np.unique(q.view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel(), return_index=True)
    return int(len(P) - len(first))


def _format_equation_terms_py(nodes, dofs, coefs, first_idx=-1, ref=None):
    parts_n = []
    parts_d = []
    parts_c = []
    if ref:
        for rn, rd, rc in ref:
            parts_n.append(int(rn))
            parts_d.append(int(rd))
            parts_c.append(0.0 if rc == 0.0 else float(rc))
        if len(nodes):
            parts_n.extend(nodes.tolist())
            parts_d.extend(dofs.tolist())
            parts_c.extend(coefs.tolist())
    else:
        nl = nodes.tolist()
        dl = dofs.tolist()
        cl = coefs.tolist()
        if 0 <= first_idx < len(nl):
            parts_n.append(nl[first_idx])
            parts_d.append(dl[first_idx])
            parts_c.append(cl[first_idx])
            del nl[first_idx]
            del dl[first_idx]
            del cl[first_idx]
        parts_n.extend(nl)
        parts_d.extend(dl)
        parts_c.extend(cl)
    total = len(parts_n)
    lines = ["*EQUATION", str(total)]
    for i in range(0, total, 4):
        j = min(i + 4, total)
        lines.append(", ".join(f"{parts_n[k]}, {parts_d[k]}, {parts_c[k]:.9g}" for k in range(i, j)))
    return "\n".join(lines)


def _format_cload_lines_py(nodes, dofs, vals):
    n = len(nodes)
    if n == 0:
        return ""
    flat = [None] * (3 * n)
    flat[0::3] = nodes.tolist()
    flat[1::3] = dofs.tolist()
    flat[2::3] = vals.tolist()
    s = ("%d, %d, %.9g\n" * n) % tuple(flat)
    return s[:-1]


# ---------------------------------------------------------------------------
# Public kernel API
# ---------------------------------------------------------------------------
def inverted_and_quality(X, conn_gmsh, want_quality=True):
    """Exact match to app/engine.py inverted() + tet_quality().

    Args:
        X: (n, 3) float64 node coordinates
        conn_gmsh: (m, 10) int64 0-based connectivity in gmsh tet10 order
        want_quality: if False, second return value is None

    Returns:
        (inv_bool (m,), q_float64 (m,) or None)
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    conn_gmsh = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    m = len(conn_gmsh)
    if m == 0:
        return np.zeros(0, dtype=bool), (np.zeros(0, dtype=np.float64) if want_quality else None)
    if _LIB is None:
        return _inverted_and_quality_np(X, conn_gmsh, want_quality=want_quality)
    inv_u8 = np.empty(m, dtype=np.uint8)
    q = np.empty(m, dtype=np.float64) if want_quality else None
    q_ptr = q.ctypes.data_as(_C_DBL_P) if want_quality else ctypes.cast(0, _C_DBL_P)
    _LIB.fm_inverted_and_quality(
        X.ctypes.data_as(_C_DBL_P),
        conn_gmsh.ctypes.data_as(_C_I64_P),
        m,
        inv_u8.ctypes.data_as(_C_U8_P),
        q_ptr,
    )
    return inv_u8.view(np.bool_), q


def inverted_subset(X, conn_gmsh, idx):
    """Evaluate inverted() only on element indices `idx`."""
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    n_idx = len(idx)
    if n_idx == 0:
        return np.zeros(0, dtype=bool)
    X = np.ascontiguousarray(X, dtype=np.float64)
    conn_gmsh = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    if _LIB is None:
        inv, _ = _inverted_and_quality_np(X, conn_gmsh[idx], want_quality=False)
        return inv
    inv_u8 = np.empty(n_idx, dtype=np.uint8)
    _LIB.fm_inverted_subset(
        X.ctypes.data_as(_C_DBL_P),
        conn_gmsh.ctypes.data_as(_C_I64_P),
        idx.ctypes.data_as(_C_I64_P),
        n_idx,
        inv_u8.ctypes.data_as(_C_U8_P),
    )
    return inv_u8.view(np.bool_)


def tet4_to_tet10(X4, conn4):
    """Parallel edge deduplication for gmsh tet10 midside order (0-1, 1-2, 0-2, 0-3, 2-3, 1-3).

    Returns:
        (X10 (n4+ne, 3), conn10_gmsh (m, 10), edge_keys (ne,) sorted (min<<28)|max, edge_pairs (ne, 2))
    """
    X4 = np.ascontiguousarray(X4, dtype=np.float64)
    conn4 = np.ascontiguousarray(conn4, dtype=np.int64)
    n4 = len(X4)
    m = len(conn4)
    if m == 0:
        return (
            X4.copy(),
            np.empty((0, 10), dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 2), dtype=np.int64),
        )
    if _LIB is None:
        return _tet4_to_tet10_np(X4, conn4)
    state = State(_LIB)
    n_edges = int(_LIB.fm_tet4_to_tet10_phase1(conn4.ctypes.data_as(_C_I64_P), m, n4, ctypes.byref(state)))
    X10 = np.empty((n4 + n_edges, 3), dtype=np.float64)
    conn10 = np.empty((m, 10), dtype=np.int64)
    edge_keys = np.empty(n_edges, dtype=np.int64)
    edge_pairs = np.empty((n_edges, 2), dtype=np.int64)
    _LIB.fm_tet4_to_tet10_phase2(
        state.take(),
        X4.ctypes.data_as(_C_DBL_P),
        conn4.ctypes.data_as(_C_I64_P),
        X10.ctypes.data_as(_C_DBL_P),
        conn10.ctypes.data_as(_C_I64_P),
        edge_keys.ctypes.data_as(_C_I64_P),
        edge_pairs.ctypes.data_as(_C_I64_P),
    )
    return X10, conn10, edge_keys, edge_pairs


def boundary_faces(conn4, n_corners=None):
    """Extract unique boundary faces matching app/engine.py FACES = ((0,1,2),(0,3,1),(1,3,2),(2,3,0)).

    Returns:
        (bf_el (n_bf,), bf_k (n_bf,), bf_c3 (n_bf, 3)) in sorted canonical (s0,s1,s2) order.
    """
    c = conn4[:, :4] if (conn4.ndim == 2 and conn4.shape[1] > 4) else conn4
    c = np.ascontiguousarray(c, dtype=np.int64)
    m = len(c)
    if m == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64)
    if _LIB is None:
        nc = int(n_corners) if n_corners is not None else int(c.max()) + 1
        return _boundary_faces_np(c, nc)
    nc = int(n_corners) if n_corners is not None else 0
    state = State(_LIB)
    n_bf = int(_LIB.fm_boundary_faces_phase1(c.ctypes.data_as(_C_I64_P), m, nc, ctypes.byref(state)))
    bf_el = np.empty(n_bf, dtype=np.int64)
    bf_k = np.empty(n_bf, dtype=np.int64)
    bf_c3 = np.empty((n_bf, 3), dtype=np.int64)
    _LIB.fm_boundary_faces_phase2(
        state.take(),
        c.ctypes.data_as(_C_I64_P),
        bf_el.ctypes.data_as(_C_I64_P),
        bf_k.ctypes.data_as(_C_I64_P),
        bf_c3.ctypes.data_as(_C_I64_P),
    )
    return bf_el, bf_k, bf_c3


def check_seams(X, node_idx=None, tol=1e-6) -> int:
    """Count duplicate quantized coordinates round(X / tol) among node_idx (or all nodes)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if node_idx is None:
        n_idx = len(X)
        if n_idx <= 1:
            return 0
        if _LIB is None:
            return _check_seams_np(X, None, float(tol))
        return int(_LIB.fm_check_seams(X.ctypes.data_as(_C_DBL_P), ctypes.cast(0, _C_I64_P), n_idx, float(tol)))
    idx = np.ascontiguousarray(node_idx, dtype=np.int64).ravel()
    n_idx = len(idx)
    if n_idx <= 1:
        return 0
    if _LIB is None:
        return _check_seams_np(X, idx, float(tol))
    return int(_LIB.fm_check_seams(X.ctypes.data_as(_C_DBL_P), idx.ctypes.data_as(_C_I64_P), n_idx, float(tol)))


def mark_touching_nodes(conn_gmsh, target_node: int, near_mask) -> None:
    """Set near_mask[node] = True for every node of every element containing target_node."""
    if _LIB is None:
        els = np.flatnonzero((conn_gmsh == target_node).any(axis=1))
        if len(els):
            near_mask[conn_gmsh[els]] = True
        return
    conn_c = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    mask_u8 = _io(near_mask, "touching nodes", np.bool_, np.uint8).view(np.uint8)
    _LIB.fm_mark_touching_nodes(
        conn_c.ctypes.data_as(_C_I64_P),
        len(conn_c),
        int(target_node),
        mask_u8.ctypes.data_as(_C_U8_P),
    )


def format_equation_terms(nodes, dofs, coefs, first_idx: int = -1, ref=None) -> str:
    """Format a CalculiX *EQUATION block (4 terms per line, %.9g)."""
    nodes = np.ascontiguousarray(nodes, dtype=np.int64)
    dofs = np.ascontiguousarray(dofs, dtype=np.int32)
    coefs = np.ascontiguousarray(coefs, dtype=np.float64)
    if _LIB is None:
        return _format_equation_terms_py(nodes, dofs, coefs, first_idx=first_idx, ref=ref)
    if ref:
        rn = np.ascontiguousarray([int(r[0]) for r in ref], dtype=np.int64)
        rd = np.ascontiguousarray([int(r[1]) for r in ref], dtype=np.int32)
        rc = np.ascontiguousarray([float(r[2]) for r in ref], dtype=np.float64)
        n_ref = len(rn)
        rn_p, rd_p, rc_p = rn.ctypes.data_as(_C_I64_P), rd.ctypes.data_as(_C_I32_P), rc.ctypes.data_as(_C_DBL_P)
    else:
        n_ref = 0
        rn_p = ctypes.cast(0, _C_I64_P)
        rd_p = ctypes.cast(0, _C_I32_P)
        rc_p = ctypes.cast(0, _C_DBL_P)
    n = len(nodes)
    cap = max(128, (n + n_ref) * 44 + 64)
    buf = np.empty(cap, dtype=np.uint8)
    n_ptr = nodes.ctypes.data_as(_C_I64_P) if n else ctypes.cast(0, _C_I64_P)
    d_ptr = dofs.ctypes.data_as(_C_I32_P) if n else ctypes.cast(0, _C_I32_P)
    c_ptr = coefs.ctypes.data_as(_C_DBL_P) if n else ctypes.cast(0, _C_DBL_P)
    written = int(
        _LIB.fm_format_equation_terms(
            n_ptr, d_ptr, c_ptr, n, int(first_idx),
            rn_p, rd_p, rc_p, n_ref,
            buf.ctypes.data_as(ctypes.c_char_p), cap,
        )
    )
    if written < 0:
        return _format_equation_terms_py(nodes, dofs, coefs, first_idx=first_idx, ref=ref)
    return ctypes.string_at(buf.ctypes.data, written).decode("ascii")


def format_cload_lines(nodes, dofs, vals) -> str:
    """Format CalculiX *CLOAD lines `node, dof, val` (%.9g), joined by newlines."""
    nodes = np.ascontiguousarray(nodes, dtype=np.int64)
    dofs = np.ascontiguousarray(dofs, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    n = len(nodes)
    if n == 0:
        return ""
    if _LIB is None:
        return _format_cload_lines_py(nodes, dofs, vals)
    cap = max(128, n * 44 + 32)
    buf = np.empty(cap, dtype=np.uint8)
    written = int(
        _LIB.fm_format_cload_lines(
            nodes.ctypes.data_as(_C_I64_P),
            dofs.ctypes.data_as(_C_I32_P),
            vals.ctypes.data_as(_C_DBL_P),
            n,
            buf.ctypes.data_as(ctypes.c_char_p),
            cap,
        )
    )
    if written < 0:
        return _format_cload_lines_py(nodes, dofs, vals)
    return ctypes.string_at(buf.ctypes.data, written).decode("ascii")


def pack_face_keys(tri_corners):
    """Pack (k, 3) 0-based triangle corner indices into sorted canonical int64 keys (s0<<42)|(s1<<21)|s2.

    A triangle with a corner outside 0..2^21-1 does not fit 21 bits a corner and gets -1, which equals no key of a face table (the
    makers of those refuse such meshes): it is looked up as "no CAD face". This happens to the other bodies behind a large part."""
    tri = np.asarray(tri_corners, dtype=np.int64)
    if len(tri) == 0:
        return np.empty(0, dtype=np.int64)
    s = np.sort(tri, axis=1)
    keys = (s[:, 0] << 42) | (s[:, 1] << 21) | s[:, 2]
    if s[:, 2].max() >= (1 << 21) or s[:, 0].min() < 0:
        keys[(s[:, 2] >= (1 << 21)) | (s[:, 0] < 0)] = -1
    return keys
