"""Runs every test file of the app on this machine and prints a pass/fail table. Exit 1 when any test file fails.

Run from the repository folder:  pixi run test   (or: python run_tests.py)
- tests/test_*.py and console/test_*.py: each file as its own script with this Python. Only a file with test_
  functions and no top-level sys.exit / __main__ block (it would do nothing as a script) goes through pytest, because
  files that call sys.exit at import break pytest collection.
- console/test/*.mjs, bridge/test_bridge.js, bridge-onshape/test_bridge.js, mcpb/test/test_bridge.mjs: with node
- the tests that open the page in a browser need Playwright, which is not in the pixi environment. Without it they are
  listed as SKIP and "not run", not as failed. CONTRIBUTING.md says how to add it; --browser then runs only these tests
- --part 2/7 runs the second of seven parts of about the same length; the parts together are all tests (the public CI
  runs them on machines of their own). The longest files are cut into their cases for this (run_case.py)
- names run only the files whose name holds one of them: python run_tests.py mcp test_jobs
- --jobs 4 runs four at a time, each with an engine lock of its own; the longest files are cut into their cases, as
  with --part. What fails there runs once more alone, because a check that measures time can fail on a busy machine;
  the last lines then say that it passed only alone
- tests/test_bench.py (the long engine benchmark, about an hour) is skipped; run it with `pixi run bench`, or pass --bench here
"""
import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import oskit

APP = Path(__file__).resolve().parent
TIMEOUT_S = 5400  # one file; a file that runs longer counts as failed (tests/test_engine.py takes 47 to 60+ min on GitHub runners)
TAIL_LINES = 25  # output lines shown for a failed file
LONG = {"test_bench.py"}  # skipped unless --bench is given
# Seconds of each file or case on Linux with the CalculiX that CI has (conda-forge), 2 cores, on 12-24 and 12-25; every other one counts as 3.
# Only --part reads this. A wrong or missing number makes a part longer or shorter, it never drops a test.
SECONDS = {
    "test_connections soft-plate": 795, "test_connections soft-plate-added": 740, "test_contact_edge": 614, "test_passes": 515,
    "test_engine rest": 421, "test_studio_assembly clevis1": 367, "test_studio_results bolted": 340, "test_slip": 286, "test_tester_fixes": 272,
    "test_studio_assembly lap1": 240, "test_studio_app find_lightest": 222, "test_dfm cnc": 78, "test_dfm flat": 74, "test_dfm plate": 48, "test_dfm other": 46, "test_dfm print": 46, "test_studio_assembly stack": 201, "test_topo": 191,
    "test_heat": 189, "test_engine loop-f-brake-pedal-01": 187, "test_run_control": 183, "test_added_part loads": 182, "test_shell": 174,
    "test_studio_assembly lap2": 165, "test_solvers": 162, "test_studio_assembly cubes": 158, "test_studio_results moving": 134,
    "test_views": 126, "test_engine loop-f-rocker-arm-01": 124, "test_engine loop-f-sprocket-carrier-01": 124, "test_joints": 124,
    "test_studio_assembly patch": 124, "test_page_text": 122, "test_studio_make process": 120, "test_studio_results fewer": 120,
    "test_studio_assembly screwed": 117, "test_size": 115, "test_shaken_sf": 112, "test_prebuckle": 110, "test_studio_app first_steps": 109,
    "test_connections smoke-fb-load": 108, "test_studio_app chart_size": 104, "test_studio_make flat_stock": 104, "test_studio_make order": 103,
    "test_studio_results bored": 101, "test_mcp": 100, "test_studio_results special": 99, "test_studio_edit lightest": 98,
    "test_studio_setup": 95, "test_yield_verdict": 94, "test_connections smoke-held-loads": 93, "test_studio_app clear_miss": 93,
    "test_studio_assembly clevis2": 93, "test_strength": 92, "test_engine column-buckle-01": 91, "test_studio_assembly clevis3": 90,
    "test_meshers": 89, "test_assembly bolt": 88, "test_wide_margin": 87, "test_studio": 84, "test_engine loop-f-battery-bracket-01": 79,
    "test_fatigue": 79, "test_studio_area": 78, "test_studio_results pictures": 77, "test_studio_results unfinished": 75,
    "test_studio_edit refused": 74, "test_connections conn-bolt-01": 72, "test_studio_results heat": 71, "test_studio_results away": 69,
    "test_engine loop-f-clevis-tab-01": 68, "test_live_reuse": 68, "test_studio_assembly chain2": 63, "test_studio_results fastens": 63,
    "test_studio_assembly chain1": 61, "test_studio_assembly names": 60, "test_undo_faces": 60, "test_stepedit": 59,
    "test_engine loop-b-shaft-torsion-01": 58, "test_studio_results swings": 56, "test_studio_assembly tube": 55,
    "test_studio_results layers": 55, "test_studio_assembly chain3": 53, "test_cadscript": 52, "test_connections seat": 52,
    "test_studio_results kept": 52, "test_engine loop-b-beam-uniform-01": 50, "test_jobs": 50, "test_studio_edit bracket": 49,
    "test_added_part bolt_faces": 48, "test_engine loop-b-3pt-bend-01": 48, "test_studio_page": 48, "test_r41_findings": 47,
    "test_studio_assembly plates1": 46, "test_studio_assembly gap": 44, "test_export": 43, "test_studio_app chart_named_size": 43,
    "test_studio_results clock": 43, "test_studio_assembly many": 41, "test_studio_assembly plates3": 41, "test_studio_results switch": 41,
    "test_engine recon-cantilever-01": 40, "test_studio_results area": 39, "test_studio_results known": 39, "test_studio_edit lost": 38,
    "test_added_part bolt_hole": 37, "test_added_part bolt_thread": 37, "test_report_page": 37, "test_studio_assembly one": 37,
    "test_studio_results column": 37, "test_drawing": 36, "test_recon": 36, "test_studio_assembly lap3": 36, "test_shop_papers": 35,
    "test_engine cantilever-modal-01": 34, "test_engine loop-b-cantilever-modal-01": 34, "test_load_cases": 34, "test_studio_results shaken": 34,
    "test_studio_results unset": 34, "test_sheet": 32, "test_studio_app last_choices": 32, "test_studio_assembly plates2": 32,
    "test_studio_assembly several": 31, "test_studio_assembly nut": 30, "test_studio_results second": 30, "test_engine topo-cantilever-01": 29,
    "test_studio_assembly thin": 29, "test_studio_results zones": 29, "test_added_part beside": 28, "test_held_loads": 28, "test_live_shape": 28,
    "test_studio_edit working": 28, "test_studio_results bodies": 28, "test_assembly forces": 27, "test_frame": 27, "test_assembly solids": 26,
    "test_connections smoke-both-held": 26, "test_engine nafems-le10": 26, "test_engine plate-hole-fatigue-01": 26,
    "test_studio_results added": 26, "test_studio_results margins": 26, "test_studio_results sums": 26, "test_shared_faces": 25,
    "test_studio_assembly offers": 25, "test_studio_edit turned": 25, "test_studio_results judged": 24, "test_filetypes": 23,
    "test_added_part bonded_pin": 22, "test_connections smoke-own-load": 22, "test_engine loop-b-fixed-fixed-modal-01": 22,
    "test_studio_results yields": 22, "test_studio_edit written": 21, "test_studio_results foot": 21, "test_cad_key": 20, "test_cadlink": 20,
    "test_cadload": 20, "test_engine plate-hole-01": 20, "test_studio_results sag": 20, "test_added_part reads": 19,
    "test_studio_results cycles": 19, "test_studio_results needed": 19, "test_studio_results warm": 19, "test_added_part supports": 18,
    "test_connections conn-shaft-01": 18, "test_pics": 18, "test_studio_app last_gaps": 18, "test_studio_edit rounding": 18,
    "test_studio_results fields": 18, "test_studio_results loads": 18, "test_connections conn-bonded-01": 17, "test_connections smoke-kin": 17,
    "test_modules_publish": 17, "test_studio_assembly solids": 17, "test_studio_results doubted": 17, "test_added_part heat": 16,
    "test_assembly contact": 16, "test_combine": 16, "test_engine cantilever-01": 16, "test_r49_findings": 16, "test_server": 16,
    "test_studio_edit script": 16, "test_studio_results follows": 16, "test_studio_results words": 16, "test_engine loop-b-clamped-plate-01": 15,
    "test_studio_results brittle": 15, "test_studio_results cased": 15, "test_connections smoke-off": 14, "test_studio_app main_numbers": 14,
    "test_studio_results colours": 14, "test_studio_results sheet": 14, "test_terminal": 14, "test_studio_make cad": 13,
    "test_studio_results onecard": 13, "test_assembly bonded": 12, "test_harness": 12, "test_studio_app notes": 12,
    "test_studio_results joined": 12, "test_studio_results numbers": 12, "test_studio_results water": 12, "test_assembly pin": 11,
    "test_check": 11, "test_fdm": 11, "test_studio_app outside_parts": 11, "test_studio_results keyed": 11, "test_studio_results probes": 11,
    "test_studio_results watts": 11, "test_r4_stress_probe": 10, "test_real_files": 10, "test_studio_draft": 10,
    "test_studio_results midcheck": 10, "test_movement": 9, "test_studio_app two_windows": 9, "test_studio_edit backs": 9,
    "test_studio_results tables": 9, "test_assembly corner": 8, "test_assembly leave": 8, "test_connections smoke-pin-k": 8, "test_mesh_build": 8,
    "test_studio_app find_any": 8, "test_studio_app slow_cad": 8, "test_studio_make groups": 8, "test_studio_results pulled": 8,
    "test_studio_results typing": 8,
}
# with --part these files are cut into their cases (run_case.py)
CUT = {"test_dfm", "test_added_part", "test_engine", "test_connections", "test_assembly", "test_studio_results", "test_studio_edit", "test_studio_app", "test_studio_make", "test_studio_assembly"}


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


def in_browser(path):
    return "playwright" in path.read_text(encoding="utf-8", errors="replace")


def cut(tests, browser):
    """The same tests, with each file of CUT replaced by one entry per case. Without --browser the browser tests only say
    "not run", so they stay whole."""
    out = []
    for label, command in tests:
        if Path(label).stem not in CUT or not browser and in_browser(APP / label):
            out.append((label, command))
            continue
        names = subprocess.run([sys.executable, "run_case.py", label, "--list"], cwd=APP, capture_output=True, text=True, check=True).stdout.split()
        if not names:
            raise SystemExit(f"{label}: run_case.py --list printed no case")
        out += [(f"{label} {name}", [sys.executable, "run_case.py", label, name]) for name in names]
    return out


def seconds(label):
    file, _, case = label.partition(" ")
    return SECONDS.get(f"{Path(file).stem} {case}".strip(), 3)


def part(tests, k, n):
    """The k-th of n parts of about the same length: the longest test first, each to the part with the least so far."""
    sums, mine = [0] * n, []
    for test in sorted(tests, key=lambda t: -seconds(t[0])):  # equal ones keep their order
        i = sums.index(min(sums))
        sums[i] += seconds(test[0])
        if i == k - 1:
            mine.append(test)
    return mine


def discover(with_bench=False, only_browser=False):
    """Returns [(label, command)] for every test file, in a fixed order."""
    tests = []
    for path in sorted((APP / "tests").glob("test_*.py")) + sorted((APP / "console").glob("test_*.py")):
        if path.name in LONG and not with_bench or only_browser and not in_browser(path):
            continue
        if runs_as_script(path):
            command = [sys.executable, str(path)]
        else:
            command = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", str(path)]
        tests.append((path.relative_to(APP).as_posix(), command))
    if only_browser:
        return tests
    node_tests = sorted((APP / "console" / "test").glob("*.mjs"))
    node_tests += [APP / "bridge" / "test_bridge.js", APP / "bridge-onshape" / "test_bridge.js", APP / "mcpb" / "test" / "test_bridge.mjs"]
    for path in node_tests:
        tests.append((path.relative_to(APP).as_posix(), ["node", str(path)]))
    return tests


def run_one(label, command, node, own=None):
    if command[0] == "node":
        command = [node, *command[1:]]
    # the same programs on every machine (CalculiX and Gmsh): set after os.environ, so a shell that picked another solver
    # or mesher cannot change what the tests run
    env = {**os.environ, "RATCHET_EXTERNAL_SOLVER": "off", "RATCHET_EXTERNAL_MESHER": "off", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    if own:  # beside other files: they do not wait for each other's engine runs
        env.setdefault("ENGINE_LOCK", str(Path(own, re.sub(r"\W+", "-", label) + ".lock")))
    started = time.monotonic()
    try:
        done = subprocess.Popen(command, cwd=APP, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace")
        output = "".join(done.communicate(timeout=TIMEOUT_S))
        # pytest exit 5 = no test ran: the whole file skipped itself (the browser tests do without Playwright)
        # a test that is its own script says it in its first line
        not_run = done.returncode == 5 and "pytest" in command and "SKIPPED" in output or done.returncode == 0 and output.startswith("SKIP: ")
        status = "SKIP" if not_run else "PASS" if done.returncode == 0 else "FAIL"
    except subprocess.TimeoutExpired:
        oskit.kill_tree(done.pid)  # with the engine, gmsh and ccx it started: they would go on, and hold the output open
        output = "".join(done.communicate()) + f"\ntimed out after {TIMEOUT_S} s"
        status = "FAIL"
    return status, time.monotonic() - started, output


def main():
    node = shutil.which("node")
    args = argparse.ArgumentParser(description="Runs every test file of the app and prints a pass/fail table.")
    args.add_argument("names", nargs="*", help="only the test files whose name holds one of these")
    args.add_argument("--jobs", type=int, default=1, metavar="N", help="run N at a time (default 1), the longest files case by case")
    args.add_argument("--bench", action="store_true", help="also the long engine benchmark, about an hour")
    args.add_argument("--browser", action="store_true", help="only the tests that open the page in a browser; they must run, a missing Playwright is a failure")
    args.add_argument("--part", metavar="K/N", default="1/1", help="the K-th of N parts of about the same length")
    args.add_argument("--list", action="store_true", help="print the names and stop")
    args = args.parse_args()
    k, n = map(int, args.part.split("/"))
    tests = discover(args.bench, args.browser)
    if args.names:
        tests = [t for t in tests if any(name in t[0] for name in args.names)]
        if not tests:
            sys.exit(f"no test file has {' or '.join(args.names)} in its name (--list shows them)")
    if n > 1 or args.jobs > 1:
        tests = cut(tests, args.browser)
    if n > 1:
        tests = part(tests, k, n)
    if args.list:
        print("\n".join(label for label, _ in tests))
        return 0
    say, alone = threading.Lock(), []

    def one(label, command, own=None):
        if command[0] == "node" and node is None:
            return label, "FAIL", 0.0, "node is not on PATH; run the tests with pixi run test"
        with say:
            print(f"running {label} ...", flush=True)
        status, took, output = run_one(label, command, node, own)
        if args.browser and status == "SKIP":
            status = "FAIL"
        if status == "FAIL":
            with say:
                lines = output.strip().splitlines(); early = [x[:600] for x in lines[:-TAIL_LINES] if x.startswith("FAIL")]
                print(f"{label} failed:\n" + "\n".join(early + lines[-TAIL_LINES:]), flush=True)
        return label, status, took, output

    if args.jobs > 1:
        longest = sorted(tests, key=lambda t: -seconds(t[0]))  # so that no long file is left for the end
        with tempfile.TemporaryDirectory(prefix="run-tests-", ignore_cleanup_errors=True) as own, ThreadPoolExecutor(args.jobs) as pool:
            done = {r[0]: r for r in pool.map(lambda t: one(*t, own), longest)}
        for label, command in tests:
            if done[label][1] == "FAIL":
                print(f"once more, alone: {label}", flush=True)
                done[label] = one(label, command)
                if done[label][1] == "PASS":
                    alone.append(label)
        results = [done[label] for label, _ in tests]
    else:
        results = [one(*t) for t in tests]

    width = max(len(label) for label, *_ in results) if results else 10
    print("\n" + f"{'test file':<{width}}  result  seconds")
    print("-" * (width + 20))
    for label, status, took, _ in results:
        print(f"{label:<{width}}  {status:<6}  {took:7.1f}")
    failed = [label for label, status, *_ in results if status == "FAIL"]
    skipped = [(label, output) for label, status, _, output in results if status == "SKIP"]
    ran = len(results) - len(skipped)
    print(f"\n{ran - len(failed)} passed, {len(failed)} failed out of {ran} test files")
    for label in alone:
        print(f"passed only alone: {label} (it failed beside other files)")
    for label, output in skipped:
        reason = next((line.split(": ", 1)[-1] for line in output.splitlines() if line.startswith("SKIP")), "skipped itself")
        print(f"not run: {label} ({reason})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
