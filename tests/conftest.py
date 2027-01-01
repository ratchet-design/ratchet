"""pytest setup for the app tests: puts the app folder (engine.py, oskit.py, ...) on sys.path, as the scripts do."""
import os
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# CalculiX and Gmsh are what the tests compare with: a solver in native/ of this PC changes nothing. A test that wants an external one names it.
for _k in ("RATCHET_EXTERNAL_SOLVER", "RATCHET_EXTERNAL_MESHER"):
    os.environ.setdefault(_k, "off")
if APP not in sys.path:
    sys.path.insert(0, APP)
