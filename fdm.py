"""3D-print layer check on the static steps of a solved level.
Per node with stress tensor s and unit build direction n: t = s n, sn = n.t (tension only: compression gives 0), tau = |t - sn n|;
n_int = 1/sqrt((max(sn,0)/Z)^2 + (tau/S)^2), worst step per node, stored as 100 above that (CAP). Z = across-layer tensile strength, S = shear.
Limits: isotropic in-plane E (printed parts are softer across layers); in-plane failure stays with the `criteria` safety factor.
Usage: python fdm.py <part_dir> [tag]   (also called by engine.py). Writes fea/<tag>/fdm.json = {node id: n}; returns the results.json block."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combine
from fatigue import CAP, in_blocks, load_stress_steps, spots, write_factors


def params(setup):
    """-> (unit build dir, Z, S, required). ValueError = invalid setup (engine exit 5)."""
    fd, m = setup["fdm"], setup.get("material", {})
    try: n = np.array(fd.get("build_dir", [0, 0, 1]), float)
    except (TypeError, ValueError): raise ValueError("fdm.build_dir needs three numbers, not all 0") from None
    if n.shape != (3,) or np.linalg.norm(n) == 0: raise ValueError("fdm.build_dir needs three numbers, not all 0")
    def num(v, name):  # a non-numeric value is an invalid setup (ValueError), not a TypeError from the comparison below
        try: return float(v)
        except (TypeError, ValueError): raise ValueError(f"{name} must be a number, got {v!r}") from None
    z = fd["z_strength_MPa"] if fd.get("z_strength_MPa") is not None else m.get("z_strength_MPa")  # an explicit 0 is refused below, not replaced
    if z is None: raise ValueError("fdm needs z_strength_MPa (this material has none in the library)")
    z = num(z, "fdm z_strength_MPa")
    s = num(fd["shear_strength_MPa"], "fdm shear_strength_MPa") if fd.get("shear_strength_MPa") is not None else z / 3 ** 0.5  # ponytail: shear = Z/sqrt(3) is an assumption, not a test value; set shear_strength_MPa when known
    if not z > 0 or not s > 0: raise ValueError("fdm z_strength_MPa and shear_strength_MPa must be > 0")
    req = num(fd.get("sf_required", 1.5), "fdm.sf_required")
    if not req > 0: raise ValueError("fdm.sf_required must be > 0")
    return n / np.linalg.norm(n), z, s, req


def criterion(t, n, z, s):
    """t[step, node, 6] (xx yy zz xy yz zx) -> (n_int, sn, tau) per node at its worst step."""
    x, y, zz, xy, yz, zx = np.moveaxis(t, -1, 0)
    tr = np.stack([x * n[0] + xy * n[1] + zx * n[2], xy * n[0] + y * n[1] + yz * n[2], zx * n[0] + yz * n[1] + zz * n[2]], -1)
    sn = tr @ n; tau = np.linalg.norm(tr - sn[..., None] * n, axis=-1)
    with np.errstate(divide="ignore"): ni = np.minimum(1 / np.sqrt((np.maximum(sn, 0) / z) ** 2 + (tau / s) ** 2), CAP)
    w = ni.argmin(0); k = np.arange(ni.shape[1])
    return ni[w, k], sn[w, k], tau[w, k]


def run(pd, tag, setup, size, preloaded=None, raw_out=None):
    n, z, s, req = params(setup)
    ids, xyz, t, out = load_stress_steps(pd, tag, combine.names(setup), preloaded=preloaded, setup=setup)
    ni, sn, tau, *axes = in_blocks(t, lambda b: (*criterion(b, n, z, s), *(criterion(b, a, z, s)[0] for a in np.eye(3))))
    if raw_out is not None: raw_out["fdm"] = (ids, ni)
    write_factors(f"{pd}/fea/{tag}/fdm.json", ids, ni)
    by = {a: round(float(axes[j][~out].min()), 4) for j, a in enumerate("xyz")}
    sp = spots(ni, xyz, ~out, 5, 2 * size)
    row = lambda i: {"node": int(ids[i]), "xyz": [round(float(x), 3) for x in xyz[i]], "n": round(float(ni[i]), 4), "sn_MPa": round(float(sn[i]), 2), "tau_MPa": round(float(tau[i]), 2)}
    w = row(sp[0])
    return {"n_min": w["n"], "node": w["node"], "xyz": w["xyz"], "sn_MPa": w["sn_MPa"], "tau_MPa": w["tau_MPa"], "build_dir": [round(float(x), 6) for x in n],
            "z_strength_MPa": z, "shear_strength_MPa": round(s, 3), "required": req, "pass": w["n"] >= req, "by_axis": by, "spots": [row(i) for i in sp]}


if __name__ == "__main__":
    pd, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "fine")
    su = json.load(open(f"{pd}/setup.json", encoding="utf-8")); m = su["mesh"]
    import materials; su["material"] = materials.fill(su["material"])
    r = run(pd, tag, su, m["size_mm"] / m.get("refine", 1.5) if tag == "fine" else m["size_mm"])
    print(json.dumps({k: r[k] for k in ("n_min", "node", "xyz", "sn_MPa", "tau_MPa", "required", "pass", "by_axis")}))
