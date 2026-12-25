"""Runs every test file of the app on this machine and prints a pass/fail table. Exit 1 when any test file fails.

Run from the repository folder:  pixi run test   (or: python run_tests.py)
- tests/test_*.py and console/test_server.py: each file as its own script with this Python. Only a file with test_
  functions and no top-level sys.exit / __main__ block (it would do nothing as a script) goes through pytest, because
  files that call sys.exit at import break pytest collection.
- console/test/*.mjs, bridge/test_bridge.js, bridge-onshape/test_bridge.js: with node
- tests/test_part_layout.py and tests/test_part_text.py open the console in a browser and need Playwright, which is not
  in the pixi environment. Without it they are listed as SKIP and "not run", not as failed. Run them with a Python that
  has pytest and playwright:  python -m pytest tests/test_part_layout.py tests/test_part_text.py
- tests/test_bench.py (the long engine benchmark, about an hour) is skipped; run it with `pixi run bench`, or pass --bench here

--part K/N runs only the K-th of N shares of the suite (1/4, 2/4, 3/4, 4/4 together are the whole suite, nothing twice),
for N machines at the same time. The two longest files are cut into their cases for this. --list prints a share and its
expected minutes without running it.
"""
import argparse
import ast
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from run_case import FILES as CUT  # with --part these files run case by case

APP = Path(__file__).resolve().parent
TIMEOUT_S = 5400  # one file; a file that runs longer counts as failed (tests/test_engine.py takes 47 to 60+ min on GitHub runners)
TAIL_LINES = 25  # output lines shown for a failed file
LONG = {"test_bench.py"}  # skipped unless --bench is given
# Measured seconds on a GitHub runner (the slower of Linux and Windows, run 51719660136), only to give every share about the same work. A wrong or missing number makes a
# share longer or shorter; it never drops a test.
OTHER_S = 2
SECONDS = {
    "tests/test_engine.py loop-f-clevis-tab-01": 1065,
    "tests/test_engine.py loop-f-brake-pedal-01": 857,
    "tests/test_engine.py loop-f-battery-bracket-01": 637,
    "tests/test_connections.py smoke-fb-load": 340,
    "tests/test_topo.py": 291,
    "tests/test_engine.py loop-f-sprocket-carrier-01": 272,
    "tests/test_engine.py rest": 239,
    "tests/test_engine.py conn-bolt-01": 234,
    "tests/test_connections.py conn-bolt-01": 225,
    "tests/test_dfm.py": 215,
    "tests/test_engine.py column-buckle-01": 145,
    "tests/test_engine.py loop-b-column-buckle-01": 131,
    "tests/test_fatigue.py": 88,
    "tests/test_engine.py loop-b-fixed-fixed-modal-01": 78,
    "tests/test_size.py": 65,
    "tests/test_engine.py loop-f-rocker-arm-01": 63,
    "tests/test_mcp.py": 53,
    "tests/test_engine.py loop-b-shaft-torsion-01": 51,
    "tests/test_export.py": 51,
    "tests/test_r41_findings.py": 47,
    "tests/test_recon.py": 47,
    "tests/test_jobs.py": 43,
    "tests/test_engine.py recon-cantilever-01": 42,
    "tests/test_engine.py loop-b-beam-uniform-01": 35,
    "tests/test_engine.py loop-b-3pt-bend-01": 34,
    "tests/test_shell.py": 32,
    "tests/test_engine.py plate-hole-fatigue-01": 30,
    "tests/test_engine.py cantilever-modal-01": 29,
    "tests/test_engine.py loop-b-cantilever-modal-01": 26,
    "tests/test_engine.py topo-cantilever-01": 25,
    "tests/test_r49_findings.py": 22,
    "tests/test_connections.py conn-shaft-01": 21,
    "tests/test_connections.py smoke-kin": 21,
    "tests/test_connections.py conn-bonded-01": 20,
    "tests/test_engine.py conn-bonded-01": 20,
    "tests/test_mesh_build.py": 20,
    "tests/test_connections.py conn-contact-01": 19,
    "tests/test_engine.py cantilever-01": 19,
    "tests/test_engine.py plate-hole-01": 19,
    "tests/test_engine.py conn-shaft-01": 18,
    "tests/test_engine.py nafems-le10": 17,
    "tests/test_engine.py loop-b-clamped-plate-01": 15,
    "console/test_server.py": 14,
    "tests/test_connections.py smoke-off": 14,
    "tests/test_pics.py": 14,
    "tests/test_frame.py": 13,
    "tests/test_modules_publish.py": 12,
    "tests/test_connections.py smoke-pin-k": 9,
    "tests/test_engine.py loop-b-lame-cylinder-01": 9,
    "tests/test_fdm.py": 9,
    "tests/test_engine.py loop-b-rotating-ring-01": 7,
    "tests/test_engine.py shell-lbracket-solid-01": 7,
    "tests/test_engine.py shell-disc-01": 6,
    "tests/test_engine.py shell-lbracket-01": 6,
    "tests/test_engine.py shell-plate-ss-01": 6,
    "tests/test_r44_findings.py": 6,
    "tests/test_r45_findings.py": 6,
    "tests/test_engine.py shell-strip-01": 5,
}


def runs_as_script(path):
    """True when the file runs its checks itself: it has a __main__ block or a top-level sys.exit (not inside a def)."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Compare) and any(isinstance(c, ast.Constant) and c.value == "__main__" for c in node.comparators):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "exit" \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "sys":
            return True
        stack.extend(ast.iter_child_nodes(node))
    return not any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in ast.walk(tree))


def discover(with_bench=False):
    """Returns [(label, command)] for every test file, in a fixed order."""
    tests = []
    for path in sorted((APP / "tests").glob("test_*.py")) + [APP / "console" / "test_server.py", APP / "console" / "test_examples.py"]:
        if path.name in LONG and not with_bench:
            continue
        if runs_as_script(path):
            command = [sys.executable, str(path)]
        else:
            command = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", str(path)]
        tests.append((path.relative_to(APP).as_posix(), command))
    node_tests = sorted((APP / "console" / "test").glob("*.mjs"))
    node_tests += [APP / "bridge" / "test_bridge.js", APP / "bridge-onshape" / "test_bridge.js"]
    for path in node_tests:
        tests.append((path.relative_to(APP).as_posix(), ["node", str(path)]))
    return tests


def cut(tests):
    """The same tests, with each file of CUT replaced by one entry per case."""
    out = []
    for label, command in tests:
        if label not in CUT:
            out.append((label, command))
            continue
        cases = subprocess.run([sys.executable, "run_case.py", label, "--list"], cwd=APP, capture_output=True, text=True, check=True).stdout.split()
        if not cases:
            raise SystemExit(f"{label} --list printed no case")
        out += [(f"{label} {case}", [sys.executable, "run_case.py", label, case]) for case in cases]
    return out


def share(tests, k, n):
    """The k-th of n shares: the longest test goes first, each to the share with the least work so far."""
    load, shares = [0.0] * n, [[] for _ in range(n)]
    for test in sorted(tests, key=lambda t: (-SECONDS.get(t[0], OTHER_S), t[0])):
        i = load.index(min(load))
        load[i] += SECONDS.get(test[0], OTHER_S)
        shares[i].append(test)
    return shares[k - 1], load[k - 1]


def run_one(label, command, node):
    if command[0] == "node":
        command = [node, *command[1:]]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    started = time.monotonic()
    try:
        done = subprocess.run(command, cwd=APP, env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=TIMEOUT_S)
        output = (done.stdout or "") + (done.stderr or "")
        # pytest exit 5 = no test ran: the whole file skipped itself (the browser tests do without Playwright)
        not_run = done.returncode == 5 and "pytest" in command and "SKIPPED" in output
        status = "PASS" if done.returncode == 0 else "SKIP" if not_run else "FAIL"
    except subprocess.TimeoutExpired as e:
        output = ((e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        output += f"\ntimed out after {TIMEOUT_S} s"
        status = "FAIL"
    return status, time.monotonic() - started, output


def main():
    parser = argparse.ArgumentParser(description="Runs the test files; see the top of this file.")
    parser.add_argument("--bench", action="store_true", help="also run the long engine benchmark")
    parser.add_argument("--part", metavar="K/N", help="run only the K-th of N shares of the suite")
    parser.add_argument("--list", action="store_true", help="print the tests instead of running them")
    args = parser.parse_args()
    node = shutil.which("node")
    tests = discover(with_bench=args.bench)
    if args.part:
        k, n = (int(x) for x in args.part.split("/"))
        if not 1 <= k <= n:
            parser.error("--part needs K/N with K from 1 to N")
        tests, seconds = share(cut(tests), k, n)
        print(f"part {k} of {n}: {len(tests)} tests, about {seconds / 60:.0f} min", flush=True)
    if args.list:
        print("\n".join(label for label, _ in tests))
        return 0
    results = []
    for label, command in tests:
        if command[0] == "node" and node is None:
            results.append((label, "FAIL", 0.0, "node is not on PATH; run the tests with pixi run test"))
            continue
        print(f"running {label} ...", flush=True)
        status, seconds, output = run_one(label, command, node)
        results.append((label, status, seconds, output))
        if status == "FAIL":
            print("\n".join(output.strip().splitlines()[-TAIL_LINES:]), flush=True)

    width = max(len(label) for label, *_ in results) if results else 10
    print("\n" + f"{'test file':<{width}}  result  seconds")
    print("-" * (width + 20))
    for label, status, seconds, _ in results:
        print(f"{label:<{width}}  {status:<6}  {seconds:7.1f}")
    failed = [label for label, status, *_ in results if status == "FAIL"]
    skipped = [(label, output) for label, status, _, output in results if status == "SKIP"]
    ran = len(results) - len(skipped)
    print(f"\n{ran - len(failed)} passed, {len(failed)} failed out of {ran} test files")
    for label, output in skipped:
        reason = next((line.split(": ", 1)[-1] for line in output.splitlines() if line.startswith("SKIPPED")), "skipped itself")
        print(f"not run: {label} ({reason})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
