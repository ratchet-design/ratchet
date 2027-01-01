"""Inherent-strain calibration from slotted cantilever coupons (teeth cut off, the arm springs up).

The coupon mesh is voxel-exact; one deck per coupon is written once and only build.fseig changes between
residual evaluations. The default fit ("linear_basis") uses that the profile is nearly linear in the strain: one
probe solve per parameter gives the sensitivity matrix, a bounded linear least-squares solve gives the estimate,
and a few Broyden-updated Gauss-Newton steps remove the small geometric nonlinearity.
"""
from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from .deck_gen import generate_am_deck, get_material, write_build_fseig
from .mesher import AMMesh, mesh_from_voxels
from .runner import AMResult, default_threads, open_batch, run_fastsolve_am

__all__ = [
    "CantileverSpec",
    "build_cantilever_mesh",
    "extract_cantilever_profile",
    "CalibrationResult",
    "calibrate_inherent_strain",
    "simulate_cantilever_profile",
    "params_to_strain",
    "load_profile",
    "MODES",
]

MODES = ("isotropic", "in_plane_isotropic", "orthotropic")


@dataclass
class CantileverSpec:
    length: float = 36.0
    width: float = 6.0
    beam_height: float = 4.0
    teeth_height: float = 4.0
    anchor_length: float = 6.0
    base_height: float = 4.0
    dx: float = 3.0                 # voxel size along the beam
    dy: float = 3.0                 # voxel size across the beam
    dz: float = 2.0                 # layer thickness
    tooth_width_voxels: int = 1
    tooth_gap_voxels: int = 1
    orientation: str = "x"          # beam along +x or +y
    support_stiffness_fraction: float = 1.0
    n_base_layers: int = 2
    base_margin: int = 1


def _nvox(L, h, what):
    n = int(round(L / h))
    if n < 1 or abs(n * h - L) > 1e-9 * max(1.0, L):
        raise ValueError(f"cantilever {what} {L} is not a multiple of the voxel size {h}")
    return n


def build_cantilever_mesh(spec: CantileverSpec = None) -> AMMesh:
    """Voxel-exact coupon: anchor pillar x in [0, anchor_length], z in [0, teeth + beam]; arm on top of periodic
    tooth columns (SUPPORTS, the sacrificial teeth) for x in [anchor_length, length], z in [0, teeth_height].
    A tooth always sits under the tip. orientation "y" swaps x and y."""
    s = spec or CantileverSpec()
    nl_ = _nvox(s.length, s.dx, "length")
    na = _nvox(s.anchor_length, s.dx, "anchor_length")
    nw = _nvox(s.width, s.dy, "width")
    nt = _nvox(s.teeth_height, s.dz, "teeth_height")
    nh = _nvox(s.beam_height, s.dz, "beam_height")
    nz = nt + nh
    part = np.zeros((nl_, nw, nz), dtype=bool)
    sup = np.zeros_like(part)
    part[:na, :, :] = True
    part[na:, :, nt:] = True
    period = s.tooth_width_voxels + s.tooth_gap_voxels
    ix = np.arange(na, nl_)
    tooth = ((nl_ - 1 - ix) % period) < s.tooth_width_voxels
    sup[ix[tooth], :, :nt] = True
    spacing = (s.dx, s.dy, s.dz)
    if s.orientation == "y":
        part, sup = part.transpose(1, 0, 2).copy(), sup.transpose(1, 0, 2).copy()
        spacing = (s.dy, s.dx, s.dz)
    elif s.orientation != "x":
        raise ValueError("orientation: 'x' or 'y'")
    return mesh_from_voxels(part, sup, np.zeros(3), spacing, s.n_base_layers, s.base_height, s.base_margin, 0.0,
                            info={"cantilever": s.orientation})


def extract_cantilever_profile(mesh: AMMesh, result: AMResult, orientation="x"):
    """Top-surface centreline (s, u_z) after the cut-off, sorted from the anchor (s = 0) to the tip (s = length)."""
    u = result.u_cutoff if result.u_cutoff is not None else result.u_as_built
    a, c = (0, 1) if orientation == "x" else (1, 0)
    P = mesh.nodes
    pm = mesh.part_node_mask
    ztop = P[pm, 2].max()
    top = pm & (np.abs(P[:, 2] - ztop) < 1e-9)
    cc = P[top, c]
    mid = 0.5 * (cc.min() + cc.max())
    cline = top & (np.abs(P[:, c] - cc[np.argmin(np.abs(cc - mid))]) < 1e-9)
    idx = np.nonzero(cline)[0]
    idx = idx[np.argsort(P[idx, a])]
    return P[idx, a].copy(), u[idx, 2].copy()


def params_to_strain(params, mode) -> np.ndarray:
    p = np.asarray(params, dtype=np.float64)
    if mode == "isotropic":
        return np.array([p[0], p[0], p[0], 0.0, 0.0, 0.0])
    if mode == "in_plane_isotropic":
        return np.array([p[0], p[0], p[1], 0.0, 0.0, 0.0])
    if mode == "orthotropic":
        return np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0])
    raise ValueError(f"mode {mode!r}: one of {MODES}")


def _strain_to_params(e6, mode):
    e = np.asarray(e6, dtype=np.float64)
    if mode == "isotropic":
        return np.array([e[:3].mean()])
    if mode == "in_plane_isotropic":
        return np.array([0.5 * (e[0] + e[1]), e[2]])
    return e[:3].copy()


class _Coupon:
    """One coupon deck written once; evaluate() rewrites build.fseig and solves. batch=True: the solves run in
    one warm `fastsolve --batch` process (deck, mesh and coarse space kept between them); call close()."""

    def __init__(self, spec, material, work_dir, exe_path, threads, tol, scan_rotation_deg, binary_mesh=True,
                 plastic=False, plastic_curve=None, batch=False):
        self.spec = spec
        self.mesh = build_cantilever_mesh(spec)
        self.scan = scan_rotation_deg
        # only the cut-off profile is used: write the last step (the cut-off), no stresses
        self.batch = open_batch(exe_path) if batch else None
        self.kw = dict(exe_path=exe_path, threads=threads, tol=tol, compute_vm=False, write_steps="last",
                       batch=self.batch)
        self.di = generate_am_deck(self.mesh, work_dir, material, (0.0,) * 6, scan_rotation_deg=scan_rotation_deg,
                                   support_stiffness_fraction=spec.support_stiffness_fraction, cutoff=True,
                                   cutoff_mode="supports_only", steps_per_layer=1, binary_mesh=binary_mesh,
                                   plastic=plastic, plastic_curve=plastic_curve)

    def evaluate(self, strain6):
        write_build_fseig(self.di.fseig_path, self.mesh, strain6, self.scan)
        res = run_fastsolve_am(self.mesh, self.di, **self.kw)
        return extract_cantilever_profile(self.mesh, res, self.spec.orientation)

    def close(self):
        if self.batch is not None:
            self.batch.close()


def simulate_cantilever_profile(strain6, spec: CantileverSpec = None, material="Ti6Al4V", work_dir=None,
                                exe_path=None, threads=None, tol=1e-9, scan_rotation_deg=0.0, binary_mesh=True,
                                plastic=False, plastic_curve=None):
    """Forward model: (s, u_z) top centreline of the coupon after the teeth are cut, for a given strain."""
    spec = spec or CantileverSpec()
    wd = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="am-cant-"))
    return _Coupon(spec, material, wd, exe_path, threads, tol, scan_rotation_deg, binary_mesh, plastic,
                   plastic_curve).evaluate(strain6)


def load_profile(path):
    """Measured profile from a .json ({"s": [...], "uz": [...]}) or a 2-column .csv (s, uz; header optional)."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        d = json.loads(p.read_text())
        return np.asarray(d["s"], dtype=np.float64), np.asarray(d["uz"], dtype=np.float64)
    rows = []
    for line in p.read_text().splitlines():
        parts = [t for t in line.replace(";", ",").replace("\t", ",").split(",") if t.strip()]
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if not rows:
        raise ValueError("no line with two numbers (s, uz)")
    a = np.array(rows, dtype=np.float64)
    return a[:, 0], a[:, 1]


@dataclass
class CalibrationResult:
    strain_tensor: np.ndarray
    params: np.ndarray
    mode: str
    rms_error: float
    max_error: float
    n_evals: int
    success: bool
    predicted_x: tuple = None
    predicted_y: tuple = None
    message: str = ""
    history: list = field(default_factory=list)

    def to_dict(self):
        def prof(p):
            return None if p is None else {"s": np.asarray(p[0]).tolist(), "uz": np.asarray(p[1]).tolist()}
        return {"mode": self.mode, "strain_tensor": np.asarray(self.strain_tensor).tolist(),
                "params": np.asarray(self.params).tolist(), "rms_error": self.rms_error,
                "max_error": self.max_error, "n_evals": self.n_evals, "success": self.success,
                "message": self.message, "predicted_x": prof(self.predicted_x), "predicted_y": prof(self.predicted_y)}


def _probe_step(lo, hi, want=-2e-3):
    """A non-zero probe amplitude inside (lo, hi): want if possible, else +|want|, else a point inside the bounds."""
    if lo < want < hi:
        return want
    if lo < -want < hi:
        return -want
    for v in (0.5 * (lo + hi), 0.5 * hi, 0.5 * lo):
        if v != 0.0 and lo <= v <= hi:
            return v
    raise ValueError(f"no non-zero probe inside bounds ({lo}, {hi})")


def calibrate_inherent_strain(measured_x, measured_y=None, mode="isotropic", material="Ti6Al4V", spec_x=None,
                              spec_y=None, x0=None, work_dir=None, exe_path=None, threads=None, tol=1e-9,
                              scan_rotation_deg=0.0, bounds=(-0.05, 0.05), max_nfev=60, parallel=True,
                              verbose=False, method="linear_basis", binary_mesh=True, plastic=False,
                              plastic_curve=None) -> CalibrationResult:
    """Fit the inherent strain to measured coupon profiles (s, u_z) after the teeth cut-off.

    isotropic: [eps] -> (eps, eps, eps); in_plane_isotropic: [eps_xy, eps_z] -> (eps_xy, eps_xy, eps_z), both from the
    x coupon; orthotropic: [exx, eyy, ezz] from an x coupon plus a y coupon (measured_y required).

    method "linear_basis" (default): d probe solves (one per parameter, u(0) = 0) give the sensitivity matrix J, a
    bounded linear least-squares solve the estimate, then at most 4 Gauss-Newton steps with rank-1 Broyden updates
    of J; scipy least_squares from the best point is the fallback if that does not converge (x0 is then unused
    except for its length). method "least_squares": scipy trust-region least_squares from x0 (finite differences).
    threads=None: default_threads(), split between the coupons when they run in parallel. binary_mesh, plastic and
    plastic_curve go to generate_am_deck (plastic coupons: the fit is then no longer near-linear in the strain, so
    the Broyden polish / least_squares fallback does more of the work).
    """
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    if method not in ("linear_basis", "least_squares"):
        raise ValueError(f"method {method!r}: 'linear_basis' or 'least_squares'")
    if mode == "orthotropic" and measured_y is None:
        raise ValueError("orthotropic calibration needs measured_y (the y coupon)")
    mat = get_material(material)
    wd = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="am-calib-"))
    n_coupons = 2 if mode == "orthotropic" else 1
    if threads is None:
        threads = max(1, default_threads() // n_coupons) if (parallel and n_coupons > 1) else default_threads()
    sx = spec_x or CantileverSpec(orientation="x")
    ckw = dict(binary_mesh=binary_mesh, plastic=plastic, plastic_curve=plastic_curve, batch=True)
    coupons = [("x", _Coupon(sx, mat, wd / "x", exe_path, threads, tol, scan_rotation_deg, **ckw),
                tuple(np.asarray(a, dtype=np.float64) for a in measured_x))]
    if measured_y is not None and mode == "orthotropic":
        sy = spec_y or CantileverSpec(orientation="y")
        coupons.append(("y", _Coupon(sy, mat, wd / "y", exe_path, threads, tol, scan_rotation_deg, **ckw),
                        tuple(np.asarray(a, dtype=np.float64) for a in measured_y)))
    if x0 is None:
        x0 = _strain_to_params(mat.default_strain, mode)
    x0 = np.clip(np.asarray(x0, dtype=np.float64), bounds[0] + 1e-12, bounds[1] - 1e-12)
    d = len(x0)
    lo = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (d,)).copy()
    hi = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (d,)).copy()
    y_meas = np.concatenate([c[2][1] for c in coupons])
    hist = []
    last = {}
    evals = []          # (params, residual, profiles) of every solve, so the answer needs no extra solve
    pool = ThreadPoolExecutor(max_workers=len(coupons)) if (parallel and len(coupons) > 1) else None

    def residual(p):
        p = np.array(p, dtype=np.float64)
        e6 = params_to_strain(p, mode)
        if pool:
            profs = list(pool.map(lambda c: c[1].evaluate(e6), coupons))
        else:
            profs = [c[1].evaluate(e6) for c in coupons]
        r = []
        for (name, _, (ms, mu)), (s, uz) in zip(coupons, profs):
            r.append(np.interp(ms, s, uz) - mu)
            last[name] = (s, uz)
        r = np.concatenate(r)
        hist.append({"params": p.tolist(), "rms": float(np.sqrt(np.mean(r ** 2)))})
        evals.append((p, r, dict(last)))
        if verbose:
            print(f"  calib eval {len(hist)}: params {p} rms {hist[-1]['rms']:.3e}")
        return r

    def best_eval():
        return min(evals, key=lambda e: float(e[1] @ e[1]))

    def run_least_squares(p0, budget):
        sol = least_squares(residual, p0, method="trf", bounds=(lo, hi), diff_step=1e-4, ftol=1e-9, xtol=1e-9,
                            x_scale=1e-3, max_nfev=budget)
        at = [e for e in evals if np.array_equal(e[0], sol.x)]
        return sol, (at[-1] if at else best_eval())

    try:
        if method == "least_squares":
            sol, (p, r, prof) = run_least_squares(x0, max_nfev)
            success, message = bool(sol.success), str(sol.message)
        else:
            ymax = max(1.0, float(np.max(np.abs(y_meas)))) if len(y_meas) else 1.0
            rms_tol = 1e-10 * ymax
            J = np.empty((len(y_meas), d))
            for j in range(d):
                pj = np.zeros(d)
                pj[j] = _probe_step(lo[j], hi[j])
                J[:, j] = (residual(pj) + y_meas) / pj[j]
            p = np.clip(lsq_linear(J, y_meas, bounds=(lo, hi), method="bvls").x, lo, hi)
            r = residual(p)
            reason = "polish budget used"
            for _ in range(4):
                if np.sqrt(np.mean(r ** 2)) < rms_tol:
                    reason = "residual below tolerance"
                    break
                if len(hist) >= max_nfev:
                    reason = "max_nfev reached"
                    break
                lb, ub = lo - p, hi - p
                dp = lsq_linear(J, -r, bounds=(np.minimum(lb, 0.0), np.maximum(ub, 0.0)), method="bvls").x
                if np.max(np.abs(dp)) < 1e-8:
                    reason = "step below tolerance"
                    break
                p_new = np.clip(p + dp, lo, hi)
                r_new = residual(p_new)
                s_ = p_new - p
                if s_ @ s_ > 1e-24:
                    J = J + np.outer((r_new - r) - J @ s_, s_) / (s_ @ s_)
                if r_new @ r_new < r @ r:
                    p, r = p_new, r_new
                else:
                    reason = "residual increased"
                    break
            p, r, prof = best_eval()
            nr = float(np.linalg.norm(r))
            grad = float(np.linalg.norm(J.T @ r)) / (float(np.linalg.norm(J)) * nr + 1e-30)
            rms = float(np.sqrt(np.mean(r ** 2)))
            converged = reason in ("residual below tolerance", "step below tolerance") or rms <= 1e-5 or grad <= 1e-3
            success, message = converged, f"linear_basis: {reason} (relative gradient {grad:.2e})"
            if not converged and len(hist) < max_nfev:
                sol, (p, r, prof) = run_least_squares(p, max_nfev - len(hist))
                p, r, prof = min([(p, r, prof), best_eval()], key=lambda e: float(e[1] @ e[1]))
                success = bool(sol.success)
                message += f"; least_squares fallback: {sol.message}"
    finally:
        if pool:
            pool.shutdown()
        for c in coupons:
            c[1].close()
    return CalibrationResult(
        strain_tensor=params_to_strain(p, mode), params=np.asarray(p), mode=mode,
        rms_error=float(np.sqrt(np.mean(r ** 2))), max_error=float(np.abs(r).max()), n_evals=len(hist),
        success=success, predicted_x=prof.get("x"), predicted_y=prof.get("y"), message=message, history=hist)
