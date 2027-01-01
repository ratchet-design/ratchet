"""C++ unit test of the sparse Cholesky factorization (src/spchol.cpp).

Run:
    python -m pytest -q fastsolve/tests/test_chol.py
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT_EXE = os.path.join(HERE, "..", "build", "fastsolve_chol_tests.exe" if os.name == "nt" else "fastsolve_chol_tests")


def test_cpp_chol_unit_suite():
    assert os.path.exists(UNIT_EXE), f"missing {UNIT_EXE}"
    r = subprocess.run([UNIT_EXE], capture_output=True, text=True)
    assert r.returncode == 0, f"fastsolve_chol_tests failed ({r.returncode}):\n{r.stdout}\n{r.stderr}"
