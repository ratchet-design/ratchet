"""Regression checks for the engine's record and setup rules. Run: python tests/test_audit2_engine.py (no solver needed).
F10 the written report echoes only the load keys the solver reads (a "magnitude" key is not read, so it is not printed);
F9 the pictures module renders an FDM layer safety factor picture (fdm_n), like the SF and fatigue fields."""
import json, os, re, sys
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_e = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()

sys.path.insert(0, HERE)
from record import model_lines  # noqa: E402

SU = {"material": {"name": "A36", "E_MPa": 200000, "nu": 0.26, "yield_MPa": 250},
      "loads": [{"type": "force", "region": "LOAD_PIN", "vector": [0, 0, -500], "magnitude": -500}]}
lines = model_lines(SU)
loads_line = next((l for l in lines if l.startswith("Loads: ")), "")
check("F10 unread magnitude key is not echoed", loads_line == "Loads: L1 Force 500 N, -Z on LOAD_PIN.", loads_line)
check("F10 magnitude is not in the report at all", "magnitude" not in "\n".join(lines), lines)

SU2 = {"material": {"name": "A36", "E_MPa": 200000, "nu": 0.26},
       "steps": [{"name": "s1", "loads": [{"type": "pressure", "region": "TOP", "p_MPa": 1.5, "junk": 3}]}, {"name": "s2", "loads": [{"type": "force", "region": "TOP", "vector": [1, 0, 0], "force": 9}]}]}
lines2 = model_lines(SU2)
loads2 = "; ".join(l for l in lines2 if l.startswith("Loads"))
check("F10 solver-read pressure value still printed, unread junk key dropped",
      loads2 == "Loads, s1: L1 Pressure 1.5 MPa on TOP.; Loads, s2: L2 Force 1 N, +X on TOP.", loads2)

SU3 = {"material": {"name": "A36", "E_MPa": 200000, "nu": 0.26},
       "loads": [{"type": "remote", "region": "TOP", "force": [0, 0, -10], "moment": [0, 5, 0], "at": [1, 2, 3], "coupling": "kinematic"}]}
loads3 = next((l for l in model_lines(SU3) if l.startswith("Loads: ")), "")
check("F10 remote load keys the solver reads are all printed",
      all(k in loads3 for k in ("orce 10 N, -Z", "moment 0.005 N·m, +Y", "at (1, 2, 3) mm", "stays rigid", "TOP")), loads3)

# the fine FDM layer safety factor picture is in the one picture table (pics.FIELDS, which the MCP result and report.md read), judged low-bad
import pics  # noqa: E402
check("F9 pics FIELDS has fdm_n with a title", pics.FIELDS.get("fdm_n", ("",))[0] == "FDM layer safety factor", pics.FIELDS.get("fdm_n"))
check("F9 fdm_n is judged low-bad like sf and fatigue_n", pics.FIELDS["fdm_n"][2] is True and pics.FIELDS["sf"][2] is True and pics.FIELDS["fatigue_n"][2] is True)

# validate: one key table per load and bc type; any other key is refused and the message names the allowed keys.
# exec the real engine definitions (not the run at import) and the real validate, with die() raising so the message comes back
vsrc = src_e[:src_e.rindex("if not WARM.get")]
old_argv = sys.argv
sys.argv = ["engine_test", HERE]
vns = {"__name__": "engine_test", "__file__": os.path.join(HERE, "engine.py")}
exec(compile(vsrc, os.path.join(HERE, "engine.py"), "exec"), vns)
sys.argv = old_argv


logged = []
vns["log"] = lambda step, msg: logged.append(str(msg))  # validate's refusal lines, as the run logs them


def refusal(S):
    logged.clear()
    try:
        vns["validate"](S)
    except (SystemExit, RuntimeError):
        pass
    return "; ".join(logged)
BASE = {"regions": {"ALL": "ALL"}, "material": {"name": "A36", "E_MPa": 200000, "nu": 0.26}, "mesh": {"size_mm": 5}}
bad_force = refusal({**BASE, "bcs": [{"region": "ALL", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "ALL", "force": [0, 0, -5]}]})
check("F10 a load key the type does not read is refused, naming the allowed keys",
      'unknown key "force"' in bad_force and "a force load takes" in bad_force and "vector" in bad_force, bad_force)
bad_bc = refusal({**BASE, "bcs": [{"region": "ALL", "dofs": [1, 2, 3], "magnitude": 2}], "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 1}]})
check("F10 an unknown bc key is refused, naming the bc keys", 'unknown key "magnitude"' in bad_bc and "a bc takes" in bad_bc, bad_bc)
ok_remote = refusal({**BASE, "bcs": [{"name": "seat", "region": "ALL", "dofs": [1, 2, 3, 4, 5, 6], "coupling": "distributing", "at": [0, 0, 0]}],
                     "loads": [{"type": "remote", "name": "torque", "region": "ALL", "force": [0, 0, 0], "moment": [1e5, 0, 0], "at": [1, 0, 0], "coupling": "distributing"}]})
check("F10 documented keys (name, at, coupling, moment) are not refused", "unknown key" not in ok_remote, ok_remote)
# every stored setup in the repo: none is refused for an unknown key
stored = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(HERE, "parts")) for f in fs if f == "setup.json")
newly = [p for p in stored if "unknown key" in refusal(json.load(open(p, encoding="utf-8")))]
check(f"F10 stored setups ({len(stored)} in parts) none refused for an unknown key", not newly, newly)

# "=expr" setup strings are evaluated by an ast whitelist, not eval
import subprocess, tempfile
safe_eval = vns["safe_eval"]; NS = {k: v for k, v in vars(__import__("math")).items() if not k.startswith("_")}; NS.update(L=120.0, t=2.5)
ESC = ["().__class__.__base__.__subclasses__()", "__import__('os').system('echo x')", "[c for c in ().__class__.__bases__]", "(lambda: 1)()", "'a'*3", "L.real", "L[0]", "sin(x=1)", "sin(*[1])",
       "1 if L else 2", "L // 2", "1 << 3", "1j", "True", "pi if 1 else 2", "open('x')", "sin", "(L)()", "sqrt.__self__", "factorial(10**9)", "9**9**9**9", "f'{L}'", "L; 1", "-sin"]
for src in ESC:
    try: v = safe_eval(src, NS); check(f"expr refused: {src}", False, f"evaluated to {v!r}")
    except Exception as ex_: check(f"expr refused: {src}", not isinstance(ex_, (OSError, KeyboardInterrupt)), repr(ex_))
for src, want in [("2", 2.0), (" L / 4 + 1 ", 31.0), ("-t**2", -6.25), ("+t", 2.5), ("sqrt(L - 20) * 2", 20.0), ("hypot(3, 4)", 5.0), ("pi", 3.141592653589793), ("(L % 7) ** 2", 1.0), ("2 * radians(180) / pi", 2.0), ("1e3 - .5", 999.5)]:
    check(f"expr value: {src}", safe_eval(src, NS) == want, safe_eval(src, NS))
logged.clear()
try: vns["exprs"]({"regions": {"R": {"plane": {"axis": "x", "at": "=().__class__"}}}}); code_ = None
except SystemExit as ex_: code_ = ex_.code
check("expr: an escape string in setup.json exits 5 with the invalid setup.json message", code_ == 5 and any("invalid setup.json: cannot evaluate" in m for m in logged), (code_, logged))
S_ok = {"loads": [{"vector": [0, 0, "=-2*sqrt(16)"]}]}; vns["exprs"](S_ok)
check("expr: a valid =expr still becomes a float through exprs", S_ok["loads"][0]["vector"][2] == -8.0, S_ok)

# an uncaught exception, main thread or worker thread, exits 2 (tool failure), never 1 (a check failed)
def run_crash(body):
    d = tempfile.mkdtemp(prefix="crash-")
    try:
        with open(os.path.join(d, "crash_engine.py"), "w", encoding="utf-8") as f: f.write(vsrc + "\n" + body + "\n")
        return subprocess.run([sys.executable, os.path.join(d, "crash_engine.py"), d], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": HERE}, timeout=120)
    finally: __import__("shutil").rmtree(d, ignore_errors=True)
r_ = run_crash("raise RuntimeError('boom main')")
check("exit 2: uncaught exception in the main thread", r_.returncode == 2 and "boom main" in r_.stderr, (r_.returncode, r_.stderr[-300:]))
r_ = run_crash("threading.Thread(target=lambda: 1 / 0).start(); time.sleep(5); sys.exit(1)")
check("exit 2: uncaught exception in a worker thread", r_.returncode == 2 and "ZeroDivisionError" in r_.stderr, (r_.returncode, r_.stderr[-300:]))
r_ = run_crash("with ThreadPoolExecutor(1) as ex_: f_ = ex_.submit(lambda: 1 / 0)\nstop_now(f_.exception())")
check("exit 2: a level that fails with a plain exception (stop_now)", r_.returncode == 2, (r_.returncode, r_.stderr[-300:]))
r_ = run_crash("sys.exit(1)")
check("exit 1 is still the deliberate check-failed exit", r_.returncode == 1, r_.returncode)
codes_ = []; _real = os._exit; os._exit = codes_.append
try:
    vns["stop_now"](ValueError("x")); vns["stop_now"](SystemExit(5))
finally: os._exit = _real
check("stop_now: plain exception -> 2, die() exit code kept", codes_ == [2, 5], codes_)

# names that reach the CalculiX deck or a mesh path, and the mating part step path
def names_refused(S): return "is not allowed" in refusal({**BASE, "bcs": [{"region": "ALL", "dofs": [1, 2, 3]}], "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 1}], **S})
for what, S in [("region name with newline", {"regions": {"ALL": "ALL", "A\n*INCLUDE, INPUT=/etc/passwd": {"plane": {"axis": "x", "at": 0}}}}),
                ("region name with comma", {"regions": {"ALL": "ALL", "A, B": {"plane": {"axis": "x", "at": 0}}}}),
                ("mating part name with a slash", {"mating_parts": [{"name": "../x", "step": "inputs/a.step", "material": {"E_MPa": 1, "nu": 0.3}}]}),
                ("connection name with a newline", {"connections": [{"name": "t\n*NODE", "type": "tie", "a": "ALL", "b": "ALL"}]}),
                ("bc name with a CR", {"bcs": [{"name": "a\rb", "region": "ALL", "dofs": [1]}]}),
                ("bc name with a tab", {"bcs": [{"name": "a\tb", "region": "ALL", "dofs": [1]}]}),
                ("bc name with a NUL", {"bcs": [{"name": "a\x00b", "region": "ALL", "dofs": [1]}]}),
                ("bc name with a backslash", {"bcs": [{"name": "..\\x", "region": "ALL", "dofs": [1]}]}),
                ("bc name with a slash", {"bcs": [{"name": "../x", "region": "ALL", "dofs": [1]}]}),
                ("bc name over 80 characters", {"bcs": [{"name": "x" * 81, "region": "ALL", "dofs": [1]}]}),
                ("empty region name", {"regions": {"ALL": "ALL", "": {"plane": {"axis": "x", "at": 0}}}}),
                ("step load name with a newline", {"steps": [{"name": "s", "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 1, "name": "x\ny"}]}], "loads": []})]:
    check(f"name refused: {what}", names_refused(S), refusal({**BASE, **S}))
check("name accepted: letters, digits, _ . -", not names_refused({"regions": {"ALL": "ALL", "TIP_1.a-b": {"plane": {"axis": "x", "at": 0}}}}), refusal(BASE))
for nm_ in ("Fixed Support", "Structural Steel (A36)", "Steel 4130 (normalized)", "Step 1", "x" * 80, "Tip face #1 [+Z]"):
    check(f"name accepted: {nm_[:30]!r}", not names_refused({"regions": {"ALL": "ALL", nm_: {"plane": {"axis": "x", "at": 0}}}, "bcs": [{"name": nm_, "region": "ALL", "dofs": [1]}], "steps": [{"name": nm_, "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 1, "name": nm_}]}], "loads": []}))
# every name in the stored setups (parts/) passes, and every setup's deck identifiers are valid, unique case-blind and without blanks
bad_n, bad_dk = [], []  # bad_dk: stored setups that hit the blank/case collision rule
for p_ in stored:
    su_ = json.load(open(p_, encoding="utf-8"))
    if not isinstance(su_, dict): continue
    ns_ = [*(su_.get("regions") or {})] + [x.get("name") for g in ("mating_parts", "connections", "bcs", "loads") for x in su_.get(g) or [] if isinstance(x, dict) and x.get("name") is not None] + [l.get("name") for s_ in su_.get("steps") or [] if isinstance(s_, dict) for l in s_.get("loads") or [] if isinstance(l, dict) and l.get("name") is not None]
    bad_n += [(p_, n) for n in ns_ if not vns["name_ok"](n)]
    if vns["name_clash"](su_): bad_dk.append(p_)
check(f"names in {len(stored)} stored setups all pass", not bad_n, bad_n[:5])
check("no stored setup has two names of one kind that are equal after removing blanks and upper-casing", not bad_dk, bad_dk[:5])
# the engine writes names as given; two names of one kind that CalculiX would merge exit 5
check("name refused: '='", names_refused({"regions": {"ALL": "ALL", "a=b": {"plane": {"axis": "x", "at": 0}}}}), refusal({**BASE, "regions": {"ALL": "ALL", "a=b": {"plane": {"axis": "x", "at": 0}}}}))
_reg = lambda *ns: {"regions": {"ALL": "ALL", **{n: {"plane": {"axis": "x", "at": 0}} for n in ns}}}
for what, S in [("regions differing by blanks", _reg("Fixed Support", "FixedSupport")), ("regions differing by case", _reg("TIP", "tip")), ("regions differing by blanks and case", _reg("Fixed Support", "fixed  support")),
                ("bcs differing by case", {"bcs": [{"name": "Fix", "region": "ALL", "dofs": [1]}, {"name": "fix", "region": "ALL", "dofs": [2]}]}),
                ("connections differing by blanks", {"connections": [{"name": "t 1", "type": "bonded", "a": "ALL", "b": "ALL"}, {"name": "T1", "type": "bonded", "a": "ALL", "b": "ALL"}]}),
                ("mating part vs PART", {"mating_parts": [{"name": "p art", "step": "test_engine.py", "material": {"E_MPa": 1, "nu": 0.3}}]}),
                ("step loads differing by case", {"steps": [{"name": "s", "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 1, "name": "Lo ad"}, {"type": "pressure", "region": "ALL", "p_MPa": 1, "name": "LOAD"}]}], "loads": []})]:
    check(f"name collision refused: {what}", "same name to CalculiX" in refusal({**BASE, **S}), refusal({**BASE, **S}))
check("name collision: the message names both names", "'Fixed Support' and 'FixedSupport'" in refusal({**BASE, **_reg("Fixed Support", "FixedSupport")}))
check("name collision: other kinds may share a name; the same step load name in two steps is one load", not any("same name to CalculiX" in refusal({**BASE, **S}) for S in [
    {"regions": {"ALL": "ALL", "Tip": {"plane": {"axis": "x", "at": 0}}}, "bcs": [{"name": "Tip", "region": "ALL", "dofs": [1]}], "connections": [{"name": "tip", "type": "bonded", "a": "ALL", "b": "ALL"}]},
    {"steps": [{"name": "s1", "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 1, "name": "L 1"}]}, {"name": "s2", "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 2, "name": "L 1"}]}], "loads": []}]))
for st in ["../secret.step", "/etc/passwd", "C:/x.step", "inputs/../../x.step", "\\\\host\\share\\x.step", "..", ""]:
    r_ = refusal({**BASE, "mating_parts": [{"name": "M", "step": st, "material": {"E_MPa": 1, "nu": 0.3}}]})
    check(f"mating step path refused: {st!r}", "inside the part folder" in r_ or "needs a unique name and a step file" in r_, r_)
check("mating step path: a file inside the part folder passes the path check", "inside the part folder" not in refusal({**BASE, "mating_parts": [{"name": "M", "step": "test_engine.py", "material": {"E_MPa": 1, "nu": 0.3}}]}))

print(f"{'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED'}")
sys.exit(1 if FAIL else 0)
