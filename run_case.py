"""Runs one case of a long test file, so that `run_tests.py --part K/N` can spread the file over several machines.
The test files stay as they are and run whole without this.

    python run_case.py tests/test_engine.py --list          the cases, one per line
    python run_case.py tests/test_engine.py cantilever-01   one of them

tests/test_engine.py: one case per folder in parts/, and "rest" for everything after its loop over parts/ (with
conn-contact-01, whose node count the rest needs). A folder the file itself skips is a case that ends at once.
The other files take the names of their cases themselves; the names are read from the file, never copied here.
"""
import ast
import glob
import importlib
import re
import runpy
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
WITH_REST = "conn-contact-01"


def before_loop(path, argv, after=0):
    """Runs the file's top-level statements up to its loop over the cases (the first top-level `for` that calls run()),
    or with after=1 up to its end, and returns its names."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    loop = next((i for i, node in enumerate(tree.body) if isinstance(node, ast.For)
                 and any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "run" for n in ast.walk(node))), None)
    if loop is None:
        sys.exit(f"{path.name}: no loop over the cases found; update run_case.py")
    sys.argv = [str(path), *argv]
    names = {"__name__": "__main__", "__file__": str(path)}
    exec(compile(ast.Module(tree.body[:loop + after], []), str(path), "exec"), names)
    return names


def engine_cases():
    parts = sorted(Path(p).parent.name for p in glob.glob(str(APP / "parts" / "*" / "setup.json")))
    if WITH_REST not in parts:
        sys.exit(f"parts/{WITH_REST} is gone; update run_case.py")
    return [p for p in parts if p != WITH_REST] + ["rest"]


def cases(path):
    if path.stem == "test_engine":
        return engine_cases()
    if path.stem == "test_connections":  # it runs on import; its first cases are the names it looks for in sys.argv
        first = re.findall(r'"([\w-]+)" in sys\.argv\[1:\]', path.read_text(encoding="utf-8"))
        names = before_loop(path, ["--list"])
        return first + [c for c in names["CASES"] if c not in names["SLOW"]]
    module = importlib.import_module(path.stem)
    if hasattr(module, "SECTIONS"):
        return [f.__name__ for f in module.SECTIONS]
    return list(module.BLOCKS if hasattr(module, "BLOCKS") else module.CASES)


def run(path, case):
    if path.stem != "test_engine":
        sys.argv = [str(path), case]
        runpy.run_path(str(path), run_name="__main__")
        return
    only, find = WITH_REST if case == "rest" else case, glob.glob
    glob.glob = lambda *a, **k: [p for p in find(*a, **k) if Path(p).name != "setup.json" or Path(p).parent.name == only]
    if case == "rest":
        sys.argv = [str(path)]
        runpy.run_path(str(path), run_name="__main__")
        return
    sys.exit(1 if before_loop(path, [], after=1)["fails"] else 0)


if __name__ == "__main__":
    file, wanted = sys.argv[1:]
    test = APP / file
    sys.path.insert(0, str(test.parent))
    known = cases(test)
    if wanted == "--list":
        print("\n".join(known))
    elif wanted in known:
        run(test, wanted)
    else:
        sys.exit(f"{test.name} has no case {wanted}")
