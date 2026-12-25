"""Runs one case of a long test file, so that `run_tests.py --part K/N` can spread the file over several machines.
The test files stay as they are and run whole without this.

    python run_case.py tests/test_engine.py --list          the cases, one per line
    python run_case.py tests/test_engine.py cantilever-01   one of them

tests/test_engine.py: one case per folder in parts/, and "rest" for everything after its loop over parts/ (with
conn-contact-01, whose node count the rest needs). A folder the file itself skips is a case that ends at once.
tests/test_connections.py: one case per benchmark, and "checks" for everything before its loop (no solver).
"""
import ast
import glob
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
WITH_REST = "conn-contact-01"


def pieces(path):
    """The file's syntax tree and the position of its loop over the cases: the first top-level `for` that calls run()."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for i, node in enumerate(tree.body):
        if isinstance(node, ast.For) and any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "run" for n in ast.walk(node)):
            return tree, i
    sys.exit(f"{path.name}: no loop over the cases found; update run_case.py")


def execute(path, tree, end=None, argv=()):
    """Runs the file's top-level statements up to `end` as a script and returns its names."""
    sys.argv = [str(path), *argv]
    sys.path.insert(0, str(path.parent))
    names = {"__name__": "__main__", "__file__": str(path)}
    exec(compile(ast.Module(tree.body[:end], []), str(path), "exec"), names)
    return names


def engine(path, case):
    tree, loop = pieces(path)
    parts = sorted(Path(p).parent.name for p in glob.glob(str(APP / "parts" / "*" / "setup.json")))
    if WITH_REST not in parts:
        sys.exit(f"parts/{WITH_REST} is gone; update run_case.py")
    cases = [p for p in parts if p != WITH_REST] + ["rest"]
    if case == "--list":
        return cases
    if case not in cases:
        sys.exit(f"{path.name} has no case {case}")
    only, find = WITH_REST if case == "rest" else case, glob.glob
    glob.glob = lambda *a, **k: [p for p in find(*a, **k) if Path(p).name != "setup.json" or Path(p).parent.name == only]
    names = execute(path, tree, None if case == "rest" else loop + 1)
    sys.exit(1 if names["fails"] else 0)


def connections(path, case):
    tree, loop = pieces(path)
    if case == "checks":
        sys.exit(1 if execute(path, tree, loop)["fails"] else 0)
    if case == "--list":
        names = execute(path, tree, loop, ["--list"])  # any argument: the checks are not run
        return ["checks"] + [c for c in names["CASES"] if c not in names["SLOW"]]
    execute(path, tree, argv=[case])


FILES = {"tests/test_engine.py": engine, "tests/test_connections.py": connections}

if __name__ == "__main__":
    file, wanted = sys.argv[1:]
    print("\n".join(FILES[file](APP / file, wanted) or []))
