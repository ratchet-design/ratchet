"""live_stress/cgmg.py reads a deck the way ccx does: several *NODE blocks add up, *NSET GENERATE, loads carried into the next step, a node id
past the others, rotation dofs and bad numbers refused, equations kept sparse. The solve itself needs pyamg and is not run here."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import oskit  # noqa: F401 - first: numpy finds its LAPACK DLL (oskit.fix_dll_path)
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "live_stress"))
import cgmg

fails = []
def check(name, ok, got=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{got}]" if not ok else ""))
    if not ok: fails.append(name)

C10 = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
MID = [(0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0, 0.5), (0, 0.5, 0.5)]
IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000000]  # one id far past the others: no array as long as the largest id

def deck(extra_bound="", tail=""):
    a = "*NODE\n" + "".join(f"{i}, {x}, {y}, {z}\n" for i, (x, y, z) in zip(IDS[:4], C10))
    b = "*NODE\n" + "".join(f"{i}, {x}, {y}, {z}\n" for i, (x, y, z) in zip(IDS[4:], MID))
    return (a + b + "*ELEMENT, TYPE=C3D10, ELSET=E\n1, " + ", ".join(map(str, IDS)) + "\n"
            "*NSET, NSET=BASE, GENERATE\n1, 3, 1\n*MATERIAL, NAME=M\n*ELASTIC\n200000, 0.3\n*SOLID SECTION, ELSET=E, MATERIAL=M\n"
            "*BOUNDARY\nBASE, 1, 3\n" + extra_bound + "*STEP\n*STATIC\n*CLOAD\n4, 3, -10.0\n*END STEP\n*STEP\n*STATIC\n*CLOAD\n4, 1, 5.0\n*END STEP\n" + tail)

def read(text):
    d = tempfile.mkdtemp(); p = os.path.join(d, "job.inp"); open(p, "w").write(text); return cgmg.read_deck(p)

def refused(text, word):
    try: read(text)
    except SystemExit as e: return word in str(e), str(e)
    return False, "read"

D = read(deck())
check("two *NODE blocks add up to 10 nodes", len(D["nid"]) == 10, len(D["nid"]))
check("*NSET GENERATE 1..3 gives 3 nodes", list(D["nsets"]["BASE"]) == [1, 2, 3], D["nsets"]["BASE"])
check("step 2 keeps step 1's load and adds its own", sorted(D["steps"][1]) == sorted([("4", 3, -10.0), ("4", 1, 5.0)]), D["steps"])
ix, keep, T, fixed, C = cgmg.constraints(D)
check("node 1000000 maps to row 9", int(ix[1000000]) == 9, ix[1000000])
check("9 base dofs fixed", int(fixed.sum()) == 9, int(fixed.sum()))
f = cgmg.loads(D, ix, T, fixed)
check("step 2 load: -10 in z and 5 in x at node 4", f[3 * 3 + 2, 1] == -10.0 and f[3 * 3, 1] == 5.0, f[9:12, 1])

Dn = read(deck().replace("*CLOAD\n4, 1, 5.0", "*CLOAD, OP=NEW\n4, 1, 5.0"))
check("OP=NEW drops the earlier load", Dn["steps"][1] == [("4", 1, 5.0)], Dn["steps"][1])

Dq = read(deck(extra_bound="*BOUNDARY\n4, 4, 6\n"))
try: cgmg.constraints(Dq); check("a *BOUNDARY on dofs 4-6 is refused", False, "taken")
except SystemExit as e: check("a *BOUNDARY on dofs 4-6 is refused", "rotation" in str(e), e)
De = read(deck().replace("4, 3, -10.0", "77, 3, -10.0"))
ixe, _, Te, fe, _ = cgmg.constraints(De)
try: cgmg.loads(De, ixe, Te, fe); check("a load on an unknown node is refused", False, "taken")
except SystemExit as e: check("a load on an unknown node is refused", "77" in str(e), e)
check("a NaN coordinate is refused", refused(deck().replace("1, 0, 0, 0", "1, nan, 0, 0", 1), "finite")[0])
check("two different *ELASTIC are refused", refused(deck() + "*MATERIAL, NAME=N\n*ELASTIC\n70000, 0.33\n", "more than one")[0])
check("nu 0.5 is refused", refused(deck().replace("200000, 0.3", "200000, 0.5"), "nu")[0])
d = tempfile.mkdtemp(); p = os.path.join(d, "job.inp"); open(p, "w").write("*INCLUDE, INPUT=job.inp\n")
try: cgmg.read_deck(p); check("an *INCLUDE loop is refused", False, "read")
except SystemExit as e: check("an *INCLUDE loop is refused", "loop" in str(e), e)

Deq = read(deck().replace("*STEP", "*EQUATION\n2\n4, 1, 1.0, 5, 1, -1.0\n*STEP", 1))
C = cgmg.constraints(Deq)[4]
check("equations stay a sparse matrix", sp.issparse(C) and C.shape == (1, 30), type(C))
P = cgmg.Proj(C); x = np.random.default_rng(0).normal(size=30)
check("Proj makes C x zero", abs((C @ P(x))).max() < 1e-12, abs(C @ P(x)).max())

sys.exit(1 if fails else 0)
