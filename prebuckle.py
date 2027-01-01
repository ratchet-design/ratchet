"""Buckling under loads that stay constant (setup `preload`) plus loads that grow (`loads`): the factor multiplies only `loads` (CONTRACT.md, "preload").

A linear static step carries the preload; the buckling step after it is a *STEP, PERTURBATION, so it starts from the stiffness and the stress of
the preloaded part: (K + Kg(preload) + factor x Kg(loads)) u = 0. Proven on a cantilever column, 10 x 10 x 290 mm steel, that buckles at 5141 N:
2000 N constant and 1000 N growing give 3.141 = (5141 - 2000) / 1000, and 1.714 when both grow. Without PERTURBATION CalculiX 2.20 forgets the
preload and gives 5.141. When the preload alone is above the buckling load, CalculiX does not fail but returns factors stuck near 1, so the
first level solves the preload alone as well and refuses the run."""
import connections, solvers


def steps(su):  # the two load cases of the deck, for engine.level_loads
    return [{"name": connections.PRE, "loads": su["preload"]["loads"]}, {"name": "static", "loads": su["loads"]}]


def scaled(lines, f):  # load lines x f; a GRAV or CENTRIF line keeps its direction, its size is the third value
    return [", ".join([*(p := x.split(", "))[:2], f"{float(p[2]) * f:.9g}", *p[3:]]) for x in lines]


def job(su, Z, loadlines):
    """The steps of a buckling deck. Z.alone: the preload is the load that grows (first_factor)."""
    pre, alone = len(Z.sl) > 1, getattr(Z, "alone", False); cl, dl = Z.sl[0] if alone else Z.sl[-1]
    moved = [", ".join([*(p := x.split(", "))[:3], f"{float(p[3]) * Z.bs:.9g}"]) if "," in x else x for x in Z.sup.move_lines(Z.stp[0])] if alone else Z.sup.move_lines({"loads": []}) if pre else []  # a support that moved for the preload does not move again with the growing loads
    # CalculiX 2.20 crashes (heap) in the buckling step when the preload had a weight or a rotation that this step no longer has: it stays, with size 0
    kept = scaled([x for x in Z.sl[0][1] if ", GRAV," in x or ", CENTRIF," in x], 0.0) if pre and not alone else []
    return ([] if alone or not pre else ["*STEP", "*STATIC", *Z.sup.move_lines(Z.stp[0]), *loadlines(*Z.sl[0]), "*NODE FILE", "U", "*EL FILE", "S", "*END STEP"]) \
        + ["*STEP, PERTURBATION" if pre and not alone else "*STEP", "*BUCKLE", solvers.buckle_card(su["buckle"]), *moved, *loadlines(scaled(cl, Z.bs), kept + scaled(dl, Z.bs)), "*NODE FILE", "U", "*END STEP"]


def first_factor(E, su, tag, size, Z):
    """Before the first level: the factor at which the preload alone buckles the part (None: never). At or below 1 the run ends here. E: engine."""
    Z.alone = True
    try:
        E.level_deck_job(su, tag, Z); r = E.buckle_rescale(su, tag, size, Z, E.level_solve(tag, size, Z, su["mesh"].get("refine", 1.5)))
        low = E.lowest_buckle([v * Z.bs for v in E.solvers.eigenvalues(E.path("fea", tag), "buckle")])
    finally: Z.alone = False; E.BUCKLE_OK.clear(); Z.bs = E.BS; Z.tried = (Z.bs,)
    f = low and low["factor"]
    if f is not None and f <= 1: E.die(2, "results", f"[{tag}] the preload alone buckles the part, at {f:.4g} times its loads. Lower the preload, or put all loads into \"loads\" to see how far they are too high")
    E.log("fea", f"[{tag}] the preload alone " + (f"would buckle the part at {f:.4g} times its loads" if f else "does not buckle the part")); E.level_deck_job(su, tag, Z)
    return f


def before(Z): return 1 if len(Z.sl) > 1 and not getattr(Z, "alone", False) else 0  # static steps before the buckling step of this deck


def post(blocks, used, body, factor):  # levels.<tag>.preload; blocks: solvers.result_blocks; body: the nodes of the Part
    import numpy as np
    from viz import mises
    def at(b):  # the rows of the used nodes in their order; a node the block has no row for (a rigid-body reference node) is NaN
        b = b[np.argsort(b[:, 0], kind="stable")]; u = np.asarray(used); k = np.minimum(np.searchsorted(b[:, 0], u), len(b) - 1)
        out = b[k, 1:].astype(float); out[b[k, 0] != u] = np.nan; return out
    top = lambda v: float(v[np.isfinite(v)].max()) if np.isfinite(v).any() else 0.0
    return {"u_max": top(np.linalg.norm(at(blocks["DISP"][0])[:, :3], axis=1)), "mises_max": top(mises(at(blocks["STRESS"][0]))[body]), "buckles_at": factor}


def words(p):  # levels.<tag>.preload of a buckling run in sentences, for report.md and job_results
    return (f"The buckling factor multiplies only the loads in \"loads\"; the preload stays constant. Preload step: largest movement {p['u_max']:.4g} mm, largest von Mises stress {p['mises_max']:.4g} MPa. "
            + (f"The preload alone would buckle the part at {p['buckles_at']:.4g} times its loads." if p.get("buckles_at") else "The preload alone does not buckle the part."))
