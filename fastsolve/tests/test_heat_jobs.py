"""Heat decks of the app as it runs them (--job job.json): the temperatures, and the stresses that come with them, of
every result time against CalculiX. The cards are those of app/thermal.py.
Usage: python -m pytest -q tests/test_heat_jobs.py"""
import json, os, subprocess, sys, tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_app_decks as decks
from test_thermal import face_rows_from_meta, make_c3d10_block, nset_plane, surface_from_meta

needs_ccx = pytest.mark.skipif(not os.path.exists(decks.ccx_exe()[0]), reason="ccx not found")
HEAT = "*CONDUCTIVITY\n50, 20\n38, 220\n*SPECIFIC HEAT\n4.8e8\n*DENSITY\n7.85e-9\n"
ELASTIC = "*ELASTIC\n210000, 0.28, 20\n150000, 0.34, 220\n*EXPANSION, ZERO=20\n1.1e-5, 20\n1.5e-5, 220\n"
PLASTIC = "*PLASTIC\n120, 0, 20\n320, 0.1, 20\n80, 0, 220\n220, 0.1, 220\n"
TIMES = [2.0, 5.0, 12.0, 20.0]
OUT = {"*HEAT TRANSFER": "*NODE FILE{0}\nNT\n*EL FILE{0}\nHFL\n*END STEP\n", "*UNCOUPLED TEMPERATURE-DISPLACEMENT": "*NODE FILE{0}\nU, NT, RF\n*EL FILE{0}\nS, HFL\n*END STEP\n"}


def deck(card, material, over_time, start=100.0):
    """A bar of 20 x 6 x 6 mm, one end held at a temperature (and clamped), a film on the other end. Over time a step
    before it takes the bar from 20 C, where it has no stress, to its start temperature, as in the app."""
    nodes, elems, nid, meta, dims = make_c3d10_block(4, 2, 2, 20.0, 6.0, 6.0)
    mech, out = "DISPLACEMENT" in card, OUT[card]
    amp = lambda n, par="AMPLITUDE": f", {par}={n}" if over_time else ""
    t = ("*NODE, NSET=NALL\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems + nset_plane("NX0", nid, dims, 0, 0) + nset_plane("NX1", nid, dims, 0, dims[0] - 1)
         + "*MATERIAL, NAME=MAT\n" + (material if mech else "") + HEAT + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n" + ("*BOUNDARY\nNX0, 1, 3\n" if mech else "")
         + f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, {20.0 if mech else start}\n")
    if over_time:
        t += "*AMPLITUDE, NAME=A1\n0, 100\n4, 180\n20, 90\n*AMPLITUDE, NAME=A2\n0, 1\n20, 1\n*AMPLITUDE, NAME=A3\n0, 0\n10, 1\n20, 0.2\n*TIME POINTS, NAME=TP\n" + "".join(f"{x}\n" for x in TIMES)
        if mech: t += f"*STEP, INC=200\n{card}\n1., 1., 1e-6, 1.\n*BOUNDARY\nNALL, 11, 11, {start}\n" + out.format(", FREQUENCY=1000")
        t += f"*STEP, INC=2000\n{card}\n0.25, 20., 2.5e-7, 0.25\n" + ("*BOUNDARY, OP=NEW\nNX0, 1, 3\n" if mech else "")
    else: t += f"*STEP, INC=200\n{card}, STEADY STATE\n0.1, 1., 1e-5, 0.5\n"
    t += f"*BOUNDARY{amp('A1')}\nNX0, 11, 11, {1 if over_time else 180}\n*FILM{amp('A2')}{amp('A2', 'FILM AMPLITUDE')}\n" + face_rows_from_meta(meta, "x1", "F", "25, 2")
    if mech: t += f"*CLOAD{amp('A3')}\n" + "".join(f"{nid(dims[0] - 1, j, k)}, 3, 1.5\n" for j in range(dims[1]) for k in range(dims[2]))
    return t + out.format(", TIME POINTS=TP" if over_time else ", FREQUENCY=1000")


def pressed_bars(push=0.0):
    """Two bars that grow against each other between walls; the heat crosses the contact. Nodes of the far ends hold them sideways.
    push: movement of the far end upwards, which tilts the joint until it is half open."""
    n1, e1, a, m1, d1 = make_c3d10_block(4, 2, 2, 20.0, 6.0, 6.0); n2, e2, b, m2, d2 = make_c3d10_block(4, 2, 2, 20.0, 6.0, 6.0, x0=20.0, node_off=1000, elem_off=1000)
    card = "*UNCOUPLED TEMPERATURE-DISPLACEMENT"
    return ("*NODE, NSET=NALL\n" + n1 + n2 + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + e1 + e2 + nset_plane("NX0", a, d1, 0, 0) + nset_plane("NX1", b, d2, 0, d2[0] - 1)
            + surface_from_meta("S1", m1, "x1") + surface_from_meta("S2", m2, "x0") + "*MATERIAL, NAME=MAT\n" + ELASTIC + HEAT + "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
            + "*SURFACE INTERACTION, NAME=SI\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1.5e6\n*GAP CONDUCTANCE\n2\n*CONTACT PAIR, INTERACTION=SI, TYPE=SURFACE TO SURFACE\nS1, S2\n"
            + "*BOUNDARY\nNX0, 1, 3\nNX1, 1, 3\n*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20\n"
            + f"*STEP, INC=200\n{card}, STEADY STATE\n0.1, 1., 1e-5, 0.5\n*BOUNDARY\nNX1, 3, 3, {push}\nNX0, 11, 11, 100\nNX1, 11, 11, 0\n" + OUT[card].format(", FREQUENCY=1000"))


def differences(text, steps, times):  # {field: largest difference / largest value} over the result times of the last step
    d = tempfile.mkdtemp(prefix="fastsolve-heat-"); open(os.path.join(d, "job.inp"), "w").write(text)
    p, env = decks.ccx_exe(); r = subprocess.run([p, "job"], cwd=d, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    ref = decks.read_frd(os.path.join(d, "job.frd")); mech = "DISP" in ref
    must = ["temperature", "heat_flux"] + ["displacement", "stress", "reactions"] * mech
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "must": must, "want": ["contact_pressure", "contact_force"], "threads": 2, "steps": steps, **({"times": times} if times else {})}, open(os.path.join(d, "job.json"), "w"))
    r = subprocess.run([decks.FAST, "--job", "job.json"], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    R, n, worst = decks.read_res(os.path.join(d, "job.res")), max(times, 1), {}
    for name, field in {"NDTEMP": "temperature", "FLUX": "heat_flux", "DISP": "displacement", "STRESS": "stress", "FORC": "reactions"}.items():
        if field not in must: continue
        got = sorted(k for k in R if k[0] == field and k[1] == steps); assert got == [(field, steps, i) for i in (range(1, n + 1) if times else [0])], got
        rows = ref[name][-n:]; size = max(abs(v).max() for _, v in rows)
        # A node without a row has 0 there
        worst[field] = max(max(abs(R[k].get(i, 0.0) - x).max() for i, x in zip(ids.tolist(), v)) for k, (ids, v) in zip(got, rows)) / size
    return worst


@needs_ccx
@pytest.mark.parametrize("card, material, over_time, limit", [
    ("*HEAT TRANSFER", "", False, 1e-3),
    ("*HEAT TRANSFER", "", True, 3e-3),
    ("*UNCOUPLED TEMPERATURE-DISPLACEMENT", ELASTIC, False, 2e-3),  # CalculiX conducts through the grown bar (THERMAL.md, section 9): 1.1e-3 of the flux
    ("*UNCOUPLED TEMPERATURE-DISPLACEMENT", ELASTIC, True, 3e-3),
    ("*UNCOUPLED TEMPERATURE-DISPLACEMENT", ELASTIC + PLASTIC, True, 1e-2),
], ids=["heat", "heat-over-time", "stress", "stress-over-time", "plastic-over-time"])
def test_heat_job(card, material, over_time, limit):
    steps = 1 + (over_time and "DISPLACEMENT" in card)
    worst = differences(deck(card, material, over_time), steps, len(TIMES) * over_time)
    print(worst)
    assert max(worst.values()) < limit, worst


@needs_ccx
def test_heat_across_a_contact():
    worst = differences(pressed_bars(), 1, 0)
    print(worst)
    assert max(worst.values()) < 1e-2, worst


def opening_bars(over_time):
    """The bars above whose joint tilts open. CalculiX passes heat where the parts touched one increment before: a second
    equal step, or short increments, let it catch up."""
    text = pressed_bars(-0.4); start = text.index("*STEP")
    if not over_time: return text + text[start:]
    tp = "*TIME POINTS, NAME=TP\n" + "".join(f"{x}\n" for x in TIMES)
    return text[:start] + tp + "*AMPLITUDE, NAME=PUSH\n0, 0, 20, 1\n" + text[start:].replace("*BOUNDARY\nNX1, 3, 3, -0.4\n", "*BOUNDARY, AMPLITUDE=PUSH\nNX1, 3, 3, -0.4\n*BOUNDARY\n").replace(", STEADY STATE\n0.1, 1., 1e-5, 0.5\n", "\n0.1, 20., 1e-5, 0.1\n").replace("INC=200", "INC=2000").replace(", FREQUENCY=1000", ", TIME POINTS=TP")


@needs_ccx
@pytest.mark.parametrize("over_time", [False, True], ids=["steady", "over-time"])
def test_a_contact_that_opens(over_time, monkeypatch):
    """With the heat of the closed joint the temperatures are 1.5 % wrong and the heat flux 18 %. Off unless asked for: see THERMAL.md."""
    monkeypatch.setenv("FS_HEAT_OPENS", "1")
    worst = differences(opening_bars(over_time), 1 if over_time else 2, len(TIMES) * over_time)
    print(worst)
    assert max(worst.values()) < 1e-3, worst


@pytest.mark.parametrize("text, reason", [
    (pressed_bars(-0.4), "opens or closes"),
    (deck("*UNCOUPLED TEMPERATURE-DISPLACEMENT", "*HYPERELASTIC, NEO HOOKE\n0.5, 0.02\n*EXPANSION, ZERO=20\n1.5e-4\n", False), "heat with rubber"),
    (deck("*UNCOUPLED TEMPERATURE-DISPLACEMENT", ELASTIC, False).replace("*STEP, INC=200", "*STEP, INC=200, NLGEOM"), "heat with large deflection"),
], ids=["opening-contact", "rubber", "large-deflection"])
def test_handed_to_calculix(text, reason):
    """Temperatures were 5.5 % (contact) and 1.5 % (rubber) off there: no result file, and the reason in words."""
    d = tempfile.mkdtemp(prefix="fastsolve-heat-"); open(os.path.join(d, "job.inp"), "w").write(text)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "must": ["temperature", "stress"], "want": [], "threads": 2, "steps": 1}, open(os.path.join(d, "job.json"), "w"))
    r = subprocess.run([decks.FAST, "--job", "job.json"], cwd=d, capture_output=True, text=True)
    assert r.returncode == 3 and reason in r.stdout + r.stderr, (r.returncode, r.stdout[-500:] + r.stderr[-300:])
    assert not os.path.exists(os.path.join(d, "job.res"))


def test_contact_forces_at_every_result_time():
    """The same bars while they warm up: at every time the force of the contact holds the wall at the far end. A step over
    time once wrote the contact at its last time only, and without the time."""
    card = "*UNCOUPLED TEMPERATURE-DISPLACEMENT"; t = pressed_bars()
    t = t.replace("*STEP, INC=200\n" + card + ", STEADY STATE\n0.1, 1., 1e-5, 0.5\n", "*TIME POINTS, NAME=TP\n" + "".join(f"{x}\n" for x in TIMES) + f"*STEP, INC=2000\n{card}\n0.25, 20., 2.5e-7, 0.25\n").replace(", FREQUENCY=1000", ", TIME POINTS=TP")
    d = tempfile.mkdtemp(prefix="fastsolve-heat-"); open(os.path.join(d, "job.inp"), "w").write(t)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "must": ["temperature", "displacement", "reactions", "contact_pressure", "contact_force"], "want": [], "threads": 2, "steps": 1, "times": len(TIMES)}, open(os.path.join(d, "job.json"), "w"))
    r = subprocess.run([decks.FAST, "--job", "job.json"], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    R = decks.read_res(os.path.join(d, "job.res")); assert sorted(k for k in R if k[0] == "contact_force") == [("contact_force", 1, 1, x) for x in TIMES], [k for k in R if k[0] == "contact_force"]
    pressed = [sum(R["contact_force", 1, 1, x].values())[0] for x in TIMES]
    held = [sum(v[0] for n, v in R["reactions", 1, i].items() if n > 1000) for i in range(1, len(TIMES) + 1)]
    print(pressed, held); assert min(map(abs, pressed)) > 1 and np.allclose(pressed, held, rtol=1e-3), (pressed, held)


if __name__ == "__main__": sys.exit(pytest.main(["-q", "-s", __file__]))
