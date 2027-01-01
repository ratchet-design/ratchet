"""Fixtures shared by the test files of the AM tool."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


@pytest.fixture(scope="session")
def exe():
    import fastsolve.am as am
    try:
        return am.find_fastsolve_exe()
    except FileNotFoundError as e:
        pytest.skip(str(e))
