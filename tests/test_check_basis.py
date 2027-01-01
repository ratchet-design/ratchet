"""A hand-calc check target belongs to the setup values it was computed from. When those change it is recomputed
(the check says it scales with the load and the loads changed by one factor) or not compared; never a Fail from a stale target."""
import contract

LOAD = lambda z: [{"type": "force", "region": "TIP", "vector": [0, 0, z]}]
BC = [{"type": "fixed", "region": "ROOT"}]


def setup(z, E=68900):
    return {"loads": LOAD(z), "bcs": BC, "material": {"E_MPa": E, "nu": 0.33, "yield_MPa": 276}}


def check(**kw):
    return {"probe": "tip_uz", "target": -0.0743, "tol_pct": 10, "source": "FL^3/3EI", **kw}


def test_no_basis_or_same_basis_is_current():
    assert contract.judge_check(check(), setup(-300)) == (-0.0743, "current")
    assert contract.judge_check(check(basis=contract.check_basis(setup(-200))), setup(-200)) == (-0.0743, "current")


def test_changed_load_without_a_known_formula_is_not_comparable():
    c = check(basis=contract.check_basis(setup(-200)))
    assert contract.judge_check(c, setup(-300)) == (-0.0743, "not_comparable")
    assert contract.judge_check(c, setup(-200, E=70000))[1] == "not_comparable"  # stiffness changed too


def test_load_scaling_formula_is_recomputed():
    c = check(basis=contract.check_basis(setup(-200)), scales="load")
    t, st = contract.judge_check(c, setup(-300))
    assert st == "recomputed" and abs(t - (-0.0743 * 1.5)) < 1e-9
    assert contract.judge_check(c, setup(-200, E=70000))[1] == "not_comparable"  # not only the load changed
    other = setup(-300); other["loads"][0]["vector"] = [10, 0, -300]
    assert contract.judge_check(c, other)[1] == "not_comparable"  # the direction changed: not one factor
    # reversed load (k < 0) is not recomputed (unsigned probes like vm_max would become negative)
    assert contract.judge_check(c, setup(200))[1] == "not_comparable"
    # editing regions or load steps invalidates the basis
    reg_su = {**setup(-200), "regions": {"TIP": {"faces": [99]}}}
    assert contract.judge_check(c, reg_su)[1] == "not_comparable"
    step_su = {**setup(-200), "steps": [{"name": "Case 1", "loads": LOAD(-200)}]}
    assert contract.judge_check(c, step_su)[1] == "not_comparable"


def test_save_stamps_the_basis_of_the_setup_it_replaces():
    prev = {**setup(-200), "checks": [check()]}
    new = {**setup(-300), "checks": [check()]}
    contract.stamp_check_basis(new, prev)
    assert new["checks"][0]["basis"] == contract.check_basis(prev)
    assert contract.judge_check(new["checks"][0], new)[1] == "not_comparable"
    first = {**setup(-300), "checks": [check()]}
    contract.stamp_check_basis(first, None)
    assert "basis" not in first["checks"][0]
