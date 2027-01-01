"""Two processes that stay loaded, so that neither a saved setup nor a run waits for Python, numpy and the compiling of engine.py:
jobs.py wait  (light: it loads nothing before its word)  and its child  check.py serve  (the engine's code and libraries).
run(part_dir, setup) is `engine.py <part> check` as a subprocess.run() call: the same exit code, stdout and stderr, and the same TimeoutExpired. The answer is the
engine's own, because its module code runs from the start for every check, with only the compiled code and the libraries kept.
launch(part_dir, args, env, out) is `jobs.py <part> <args>` as a Popen: the pair becomes that run, and the next pair starts when the run is over.
A pair does one thing at a time and a new one starts while it is busy, so a slow, hung or crashed one never holds up another part. It ends with this process
(its stdin closes), and one that is dead or older than the app's own code is not used."""
import io, json, os, subprocess, sys, threading, time, types
from pathlib import Path
import oskit  # before numpy

APP = Path(__file__).resolve().parent
ENGINE = str(APP / "engine.py")
NO_WORD = 75  # the exit code of a process that ended without a run
_IDLE, _LOCK = [], threading.Lock()


def code_time():
    """Changes with any of the app's own files."""
    return sorted((f.name, f.stat().st_mtime_ns) for d in (APP, APP / "console", APP / "solver") if d.is_dir() for f in os.scandir(d) if f.name.endswith(".py"))


def start():
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}  # Ratchet's own Python makes small products only: numpy's thread buffers would only take memory
    was = code_time(); p = subprocess.Popen([sys.executable, str(APP / "jobs.py"), "wait"], cwd=APP, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", **oskit.new_group())
    p.code_time = was; return p


def end(p):
    oskit.kill_tree(p.pid); p.wait(); p.stdout.close()
    try: p.stdin.close()
    except OSError: pass  # what it never read


def warm(after=0):
    """One pair loaded ahead of the first check and the first run, in the background."""
    def go():
        time.sleep(after)
        if _IDLE: return
        try: p = start()
        except OSError: return
        keep(p)
    threading.Thread(target=go, daemon=True).start()


def keep(p):
    with _LOCK:
        if not _IDLE: _IDLE.append(p); return
    end(p)


def kept():
    """The loaded pair when there is one that can still be used, else None."""
    with _LOCK: p = _IDLE.pop() if _IDLE else None
    if p is None or p.poll() is None and getattr(p, "code_time", None) in (None, code_time()): return p
    end(p)


def said(p, word, timeout):
    """The pair's answer to a word, a line; "" when it died or took longer than timeout, and then it is gone. [answer, too late]."""
    late = []; t = threading.Timer(timeout, lambda: (late.append(1), oskit.kill_tree(p.pid))); t.daemon = True; t.start()
    try: p.stdin.write(json.dumps(word) + "\n"); p.stdin.flush(); r = p.stdout.readline()
    except (OSError, ValueError): r = ""
    finally: t.cancel()
    return r if r.endswith("\n") and not late else "", bool(late)


def run(pd, setup, timeout=60):
    args = [sys.executable, ENGINE, str(pd), "check"]
    while True:
        p = kept(); was = p is not None
        if not was: p = start()
        r, late = said(p, {"part": str(pd), "setup": setup}, timeout)
        if r: keep(p); return subprocess.CompletedProcess(args, *json.loads(r))
        end(p)
        if late: raise subprocess.TimeoutExpired(args, timeout)
        if not was: return subprocess.CompletedProcess(args, 2, "", "the setup check stopped before it answered")
        # a kept pair that died: once more on a new one


def launch(pd, args, env, out):
    """A run of jobs.py in the background, stdout and stderr in the file out (emptied first). It leads its own process group and outlives this process."""
    open(out, "wb").close(); script = os.environ.get("SOLVE_ENGINE", str(APP / "jobs.py")); p = kept() if args in ([], ["coarse"], ["mesh"]) and "SOLVE_ENGINE" not in os.environ else None
    if p:
        if said(p, {"run": [str(pd), *args], "env": env, "out": str(out), "at": time.time()}, 5)[0]: p.stdin.close(); p.stdout.close()
        else: end(p); p = None
    if not p:
        with open(out, "ab") as f: p = subprocess.Popen([sys.executable, script, str(pd), *args], env=env, cwd=APP, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, **oskit.new_group())
    threading.Thread(target=lambda: (p.wait(), warm(2)), daemon=True).start()  # not beside the run, which wants the memory and the cores, and not beside the page that shows its result
    return p


def become(word, script):
    """This process turns into the run the word names: its environment (PATH stays: oskit put this Python's folders there), its output and its arguments."""
    env = {k: v for k, v in word["env"].items() if k != "PATH"}
    for k in [k for k in os.environ if k not in env and k != "PATH"]: del os.environ[k]
    os.environ.update(env); oskit.few_threads()
    if word.get("out"):
        f = os.open(word["out"], os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0)); os.lseek(f, 0, os.SEEK_END); os.dup2(f, 1); os.dup2(f, 2); os.close(f)
        sys.stdout, sys.stderr = (open(n, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False) for n in (1, 2))
    f = os.open(os.devnull, os.O_RDONLY); os.dup2(f, 0); os.close(f); sys.stdin = open(0, encoding="utf-8", closefd=False)
    sys.argv = [script, *word["run"]]


def answer(code, pd, setup):
    """[exit code, stdout, stderr] of the engine's check mode."""
    import traceback
    io_ = sys.stdin, sys.stdout, sys.stderr, sys.argv; out, err, rc = io.StringIO(), io.StringIO(), 0
    sys.stdin, sys.stdout, sys.stderr, sys.argv = io.StringIO(json.dumps(setup)), out, err, [ENGINE, pd, "check"]
    try:
        ns = {"__name__": "engine_check", "__file__": ENGINE}
        exec(code, ns)  # the file runs its own main()
    except SystemExit as ex: rc = ex.code if isinstance(ex.code, int) else 0 if ex.code is None else 2
    except BaseException: rc = 2; traceback.print_exc(file=err)  # as engine._crash: a failure on our side
    finally: sys.stdin, sys.stdout, sys.stderr, sys.argv = io_
    return [rc, out.getvalue(), err.getvalue()]


def serve():
    code = compile(open(ENGINE, encoding="utf-8").read(), ENGINE, "exec")
    answer(code, str(APP / "no-part"), {})  # loads numpy and the engine's modules
    import multiprocessing.connection, contract  # what a run would load first of all
    contract.version(); oskit.physical_cores()
    while line := sys.stdin.readline():
        word = json.loads(line)
        if "run" not in word: print(json.dumps(answer(code, word["part"], word["setup"])), flush=True); continue
        become(word, ENGINE); m = sys.modules["__main__"] = types.ModuleType("__main__"); m.__dict__.update(__file__=ENGINE, ASKED=word["at"])
        contract.RUN_LIMIT_S = 60 * float(os.environ.get("RUN_TIME_LIMIT_MIN") or 60)
        exec(code, m.__dict__); return  # its own exit code, as python engine.py ends
    os._exit(NO_WORD)


if __name__ == "__main__" and sys.argv[1:] == ["serve"]: serve()
